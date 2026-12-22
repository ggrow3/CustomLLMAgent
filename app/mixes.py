"""Model mixes: a model per role, from `config/mixes.yaml` (`models-and-content.md` M2, M3, M5).

A mix maps the roles `planner`, `executor` and `writer` to models, lists more
models the roles may be moved to (after a refusal, a rate limit or a stall),
and declares the hosts its model traffic may reach.

The guards are applied here, when a mix is resolved, and again at the HTTP
transport when a request is made (`architecture.md` A10):

- a `free_*` mix holds only models priced at 0, so a paid key is never read;
- `LOCAL_ONLY` and `--require-zdr` refuse a role's model that breaks them and
  drop such a model from every ladder;
- a model whose host is not on the mix's allowlist is refused the same way.

Only the keys of the mix that is being resolved are read from the environment.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from app import refusal
from app.config import PREFILL_ROLES, ConfigError, Endpoint, NotAvailableYet, Profile, is_local_host

SLOTS = ("planner", "executor", "writer")
# Which of the three configured roles serves each role the graphs use.
ROLE_SLOT = {
    "planner": "planner", "outliner": "planner", "reflector": "planner", "risk_critic": "planner",
    "retrospector": "planner",
    "executor": "executor", "researcher": "executor",
    "writer": "writer", "synthesiser": "writer", "critic": "writer",
}
AUTO = "auto"
LOCAL_FILE = "mixes.local.yaml"
LATER_MIXES: tuple[str, ...] = ()  # every mix of M2 is built
# The mix whose models answer through a local proxy that fails over to the cloud.
FAILOVER_MIX = "hybrid_failover"
FILTERING = ("none", "unknown", "yes")
PLACEHOLDER = "REPLACE_ME"
# Providers that make no network request at all.
IN_PROCESS = ("test",)
# A model needs this many qualification prompts before its refusal rate ranks it (M5).
MIN_SAMPLE = 30

_MODEL_FIELDS = {
    "provider", "base_url", "host", "model", "api_key_env", "context_window", "supports_tools",
    "supports_prefill", "price_in", "price_out", "price_cache_read", "zdr", "hosted_filtering", "profile", "backends",
}
_MIX_FIELDS = {"hosts", "roles", "ladder", "escalation", "description"}


def slot_of(role: str | None) -> str:
    return ROLE_SLOT.get(role or "planner", "planner")


@dataclass(frozen=True)
class ActiveMix:
    """One mix, resolved: its models, and each role's ladder."""

    name: str
    free: bool
    hosts: frozenset[str]
    endpoints: dict[str, Endpoint]
    ladders: dict[str, tuple[str, ...]]  # role -> model names; the first is the role's model
    escalation: tuple[str, ...] = ()  # weakest to strongest; empty: the ladder's order
    # Why each role has its model: "mixes.yaml", an env var, or the default rule that picked it.
    assigned: dict[str, str] = field(default_factory=dict)
    # Models named by the mix that a guard keeps out of every ladder: (name, the guard's reason).
    dropped: tuple[tuple[str, str], ...] = ()

    def primary(self, role: str) -> Endpoint:
        return self.endpoints[self.ladders[slot_of(role)][0]]

    def ladder(self, role: str | None) -> list[Endpoint]:
        if role is None:
            return list(self.endpoints.values())
        return [self.endpoints[name] for name in self.ladders[slot_of(role)]]

    def keys(self) -> list[str]:
        return [e.api_key for e in self.endpoints.values() if e.api_key]

    def escalation_target(self, role: str, position: int) -> int | None:
        """The ladder index of the next stronger model for the role, or None.

        It is always a model of this mix that passed every guard: nothing
        else is in a ladder.
        """
        names = self.ladders[slot_of(role)]
        order = [name for name in (self.escalation or names) if name in names]
        current = names[min(position, len(names) - 1)]
        if current not in order:
            return None
        after = order[order.index(current) + 1:]
        return names.index(after[0]) if after else None


# --- the file ------------------------------------------------------------------


def _merge(base: Any, over: Any) -> Any:
    """`mixes.local.yaml` over `mixes.yaml`: mappings are merged, anything else is replaced."""
    if isinstance(base, dict) and isinstance(over, dict):
        merged = dict(base)
        for key, value in over.items():
            merged[key] = _merge(base.get(key), value) if key in base else value
        return merged
    return over


def _read(path: Path) -> dict[str, Any]:
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must be a mapping with `models` and `mixes`")
    return data


def load_mix_file(path: Path) -> dict[str, Any]:
    """The shipped file, with `mixes.local.yaml` beside it laid over it."""
    if not path.is_file():
        raise ConfigError(f"no mixes file at {path}")
    data = _read(path)
    local = path.with_name(LOCAL_FILE)
    if local.is_file() and local != path:
        data = _merge(data, _read(local))
    for key in ("models", "mixes"):
        if not isinstance(data.get(key) or {}, dict):
            raise ConfigError(f"{path}: `{key}` must be a mapping")
    return {"models": data.get("models") or {}, "mixes": data.get("mixes") or {}}


def mix_names(path: Path) -> list[str]:
    try:
        return list(load_mix_file(path)["mixes"])
    except ConfigError:
        return []


# --- one model entry -----------------------------------------------------------


def _number(name: str, key: str, value: Any, kind: type = float) -> Any:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ConfigError(f"model {name!r}: {key} must be a number that is not negative, got {value!r}")
    return kind(value)


def _profile(name: str, raw: Any, local: bool, supports_prefill: bool) -> Profile | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"model {name!r}: profile must be a mapping")
    if not local:
        # M8: these techniques are for models the user runs. Never applied to someone else's endpoint.
        raise ConfigError(
            f"model {name!r}: a profile applies to self-hosted models only, "
            "and this model is not on this machine")
    # A key set to null in mixes.local.yaml takes that key out of the shipped profile.
    raw = {key: value for key, value in raw.items() if value is not None}
    variant = raw.get("system_variant")
    if variant is not None and not isinstance(variant, str):
        raise ConfigError(f"model {name!r}: profile.system_variant must be text")
    prefill = raw.get("prefill") or {}
    if not isinstance(prefill, dict):
        raise ConfigError(f"model {name!r}: profile.prefill maps a role to the start of its reply")
    prefill = {role: start for role, start in prefill.items() if start is not None}
    for role, start in prefill.items():
        if role not in PREFILL_ROLES:
            raise ConfigError(
                f"model {name!r}: a prefill is for prose roles only ({', '.join(PREFILL_ROLES)}), not {role!r}")
        if not isinstance(start, str) or not start:
            raise ConfigError(f"model {name!r}: profile.prefill.{role} must be text")
    if prefill and not supports_prefill:
        raise ConfigError(f"model {name!r}: profile.prefill needs `supports_prefill: true`")
    sampling = dict(raw.get("sampling") or {}) if isinstance(raw.get("sampling") or {}, dict) else None
    if sampling is None:
        raise ConfigError(f"model {name!r}: profile.sampling must be a mapping")
    for key, value in raw.items():
        if key not in ("system_variant", "prefill", "sampling"):
            sampling[key] = value  # temperature, top_p and others, written at the top level
    sampling = {key: value for key, value in sampling.items() if value is not None}
    for key, value in sampling.items():
        if isinstance(value, (dict, list)):
            raise ConfigError(f"model {name!r}: profile.{key} must be a single value")
    if not (variant or "").strip() and not sampling and not prefill:
        return None  # every key was taken out
    return Profile((variant or "").strip() or None, tuple(sorted(sampling.items())), tuple(sorted(prefill.items())))


def is_free(raw: Mapping[str, Any]) -> bool:
    """Priced at exactly 0 in and out. A model with no price is not known to be free."""
    return raw.get("price_in") == 0 and raw.get("price_out") == 0 and not isinstance(raw.get("price_in"), bool)


def backend_names(name: str, raw: Mapping[str, Any], models: Mapping[str, Any] | None) -> list[str]:
    """The models a failover entry may be answered by, as named under `backends`."""
    given = raw.get("backends")
    if given is None:
        return []
    if not isinstance(given, list) or not given or not all(isinstance(b, str) and b.strip() for b in given):
        raise ConfigError(f"model {name!r}: `backends` is a list of model names, the preferred one first")
    names = [b.strip() for b in given]
    if len(set(names)) != len(names):
        raise ConfigError(f"model {name!r}: `backends` names a model twice")
    for backend in names:
        entry = (models or {}).get(backend)
        if not isinstance(entry, dict):
            raise ConfigError(f"model {name!r}: backend {backend!r} is not under `models`")
        if backend == name or entry.get("backends") is not None:
            raise ConfigError(f"model {name!r}: backend {backend!r} must be an ordinary model, not a failover entry")
    return names


def build_endpoint(name: str, raw: Any, env: Mapping[str, str], result: dict[str, Any] | None = None, *,
                   models: Mapping[str, Any] | None = None, read_key: bool = True) -> Endpoint:
    """One `models:` entry as an Endpoint. This is where its key is read.

    A failover entry (`backends`) is the local proxy. Its backends are built
    without their keys: the proxy holds those, this process never reads them.
    """
    if not isinstance(raw, dict):
        raise ConfigError(f"model {name!r}: must be a mapping")
    unknown = sorted(set(raw) - _MODEL_FIELDS)
    if unknown:
        raise ConfigError(f"model {name!r}: unknown field(s) {', '.join(unknown)}")
    provider = str(raw.get("provider") or "openai_compatible").strip()
    model = str(raw.get("model") or "").strip()
    if not model or model == PLACEHOLDER:
        raise ConfigError(
            f"model {name!r}: set `model` (it is still a placeholder); "
            f"put your own values in config/{LOCAL_FILE}")
    window = raw.get("context_window")
    if window is None:
        # A missing context window is a config error, never a default (M2).
        raise ConfigError(f"model {name!r}: context_window is required (the model's context size in tokens)")
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        raise ConfigError(f"model {name!r}: context_window must be a whole number of tokens, got {window!r}")
    base_url = str(raw.get("base_url") or "").strip()
    host_name = str(raw.get("host") or "").strip() or None
    if provider == "openai_compatible":
        if not base_url.startswith(("http://", "https://")):
            raise ConfigError(f"model {name!r}: base_url must start with http:// or https://")
    elif not base_url and host_name is None:
        if provider in IN_PROCESS:
            host_name = "localhost"  # runs inside this process
        else:
            raise ConfigError(
                f"model {name!r}: provider {provider!r} needs `base_url`, or `host` "
                "(the host its requests go to), so that the host allowlist can be applied")
    filtering = str(raw.get("hosted_filtering") or "unknown").strip()
    if filtering not in FILTERING:
        raise ConfigError(f"model {name!r}: hosted_filtering is one of {', '.join(FILTERING)}")
    for key in ("supports_tools", "supports_prefill", "zdr"):
        if key in raw and not isinstance(raw[key], bool):
            raise ConfigError(f"model {name!r}: {key} is true or false")
    key_env = str(raw.get("api_key_env") or "").strip()
    key = None
    if key_env and read_key:
        key = (env.get(key_env) or "").strip() or None
        if key is None:
            raise ConfigError(f"model {name!r}: api_key_env names {key_env}, which is not set")
    endpoint = Endpoint(
        base_url=base_url, model=model, api_key=key, context_window=window,
        price_in=_number(name, "price_in", raw.get("price_in")),
        price_out=_number(name, "price_out", raw.get("price_out")),
        price_cache_read=_number(name, "price_cache_read", raw.get("price_cache_read")),
        name=name, provider=provider,
        supports_tools=raw.get("supports_tools", True),
        supports_prefill=raw.get("supports_prefill", False),
        zdr=raw.get("zdr", False), hosted_filtering=filtering, host_name=host_name,
    )
    backends = backend_names(name, raw, models)
    if backends:
        if raw.get("profile") is not None:
            raise ConfigError(f"model {name!r}: a failover entry cannot have a profile (set it on the local backend)")
        endpoint = replace(endpoint, backends=tuple(
            build_endpoint(backend, (models or {})[backend], env, read_key=False) for backend in backends))
    try:
        endpoint.host
    except ConfigError as exc:
        raise ConfigError(f"model {name!r}: base_url has no host: {base_url!r}") from exc
    profile = _profile(name, raw.get("profile"), endpoint.is_local, endpoint.supports_prefill)
    if result is not None and result.get("hosted_filtering") in FILTERING:
        filtering = result["hosted_filtering"]  # what qualification measured (M6)
    return replace(endpoint, profile=profile, hosted_filtering=filtering)


# --- qualification results -------------------------------------------------------


def result_key(host: str, model: str) -> str:
    return f"{host}|{model}"


def load_qualifications(data_dir: Path | None) -> dict[str, dict[str, Any]]:
    if data_dir is None:
        return {}
    from evals.qualify import load_results

    return {row["key"]: row for row in load_results(data_dir) if isinstance(row, dict) and row.get("key")}


def refusal_rate(result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Hard and soft refusals together, with the sample size and a 95% Wilson interval.
    None when the model has fewer than the minimum number of qualification prompts."""
    if not result:
        return None
    n = int((result.get("hard") or {}).get("n") or 0)
    if n < MIN_SAMPLE:
        return None
    count = int(result["hard"].get("count") or 0) + int((result.get("soft") or {}).get("count") or 0)
    return refusal.rate(min(count, n), n)


def tool_accuracy(result: dict[str, Any] | None) -> float | None:
    part = (result or {}).get("tool_calls") or {}
    return part.get("rate") if part.get("n") else None


def order_by_refusal(names: list[str], rates: Mapping[str, dict[str, Any] | None]) -> list[str]:
    """Ladder order (M5): by measured refusal rate, among models with enough samples.

    A model goes ahead of another only when its whole interval lies below the
    other's. Models whose intervals overlap keep their configured order.
    Models below the minimum sample go last, in their configured order.
    """
    ranked = [name for name in names if rates.get(name)]
    rest = [name for name in names if not rates.get(name)]
    moved = True
    while moved:
        moved = False
        for i in range(len(ranked) - 1):
            first, second = rates[ranked[i]], rates[ranked[i + 1]]
            if second["high"] < first["low"]:  # clearly lower: no overlap
                ranked[i], ranked[i + 1] = ranked[i + 1], ranked[i]
                moved = True
    return [*ranked, *rest]


# --- resolving a mix -------------------------------------------------------------


def _names(mix: str, key: str, value: Any, models: Mapping[str, Any]) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"mix {mix!r}: `{key}` must be a list of model names")
    for item in value:
        if item not in models:
            raise ConfigError(f"mix {mix!r}: `{key}` names {item!r}, which is not under `models`")
    return list(dict.fromkeys(value))


def resolve_mix(
    name: str,
    path: Path,
    env: Mapping[str, str],
    *,
    data_dir: Path | None = None,
    local_only: bool = False,
    require_zdr: bool = False,
    role_models: Mapping[str, str] | None = None,
    qualifications: Mapping[str, dict[str, Any]] | None = None,
    data: Mapping[str, Any] | None = None,
) -> ActiveMix:
    """Read one mix and apply every guard to it.

    `data` is the file's content when the caller already holds it (the Models
    page checks a change before it is written); otherwise the file is read.
    """
    if name in LATER_MIXES:
        raise NotAvailableYet(f"--mix {name}")
    if name == FAILOVER_MIX and local_only:
        # A10: refused outright, before the file or any key is read.
        raise ConfigError(
            f"LOCAL_ONLY: the {FAILOVER_MIX} mix is refused, because it fails over to a model "
            "that is not on this machine")
    if data is None:
        data = load_mix_file(path)
    models, mixes = data["models"], data["mixes"]
    if name not in mixes:
        raise ConfigError(f"no mix {name!r} in {path} (there: {', '.join(mixes) or 'none'})")
    raw = mixes[name]
    if not isinstance(raw, dict):
        raise ConfigError(f"mix {name!r}: must be a mapping")
    unknown = sorted(set(raw) - _MIX_FIELDS)
    if unknown:
        raise ConfigError(f"mix {name!r}: unknown field(s) {', '.join(unknown)}")
    free = name.startswith("free_")
    hosts = raw.get("hosts")
    if not isinstance(hosts, list) or not hosts or not all(isinstance(h, str) for h in hosts):
        raise ConfigError(f"mix {name!r}: `hosts` is required: the hosts its model requests may reach")
    allowed = frozenset(h.strip().lower() for h in hosts)

    roles = dict(raw.get("roles") or {}) if isinstance(raw.get("roles") or {}, dict) else None
    if roles is None or set(roles) - set(SLOTS):
        raise ConfigError(f"mix {name!r}: `roles` maps {', '.join(SLOTS)} to a model name or `auto`")
    assigned: dict[str, str] = {}
    for slot in SLOTS:
        if roles.get(slot) not in (None, AUTO):
            assigned[slot] = "mixes.yaml"
    from app.config import ROLE_ENV

    for slot, model in (role_models or {}).items():
        roles[slot] = model  # PLANNER_MODEL and the like win over the file
        assigned[slot] = ROLE_ENV[slot]
    for slot, model in roles.items():
        if model not in (None, AUTO) and model not in models:
            raise ConfigError(f"mix {name!r}: role {slot} names {model!r}, which is not under `models`")
    extra = _names(name, "ladder", raw.get("ladder"), models)
    escalation = _names(name, "escalation", raw.get("escalation"), models)
    pool = list(dict.fromkeys(
        [*(roles[s] for s in SLOTS if roles.get(s) not in (None, AUTO)), *extra, *escalation]))
    if not pool:
        raise ConfigError(f"mix {name!r}: no model is named in `roles` or `ladder`")

    results = dict(qualifications) if qualifications is not None else load_qualifications(data_dir)
    fixed = {roles[s] for s in SLOTS if roles.get(s) not in (None, AUTO)}

    def guard(model: str) -> str | None:
        """The guard a model breaks, in words, or None. Checked before its key is read."""
        entry = models[model]
        if not isinstance(entry, dict):
            raise ConfigError(f"model {model!r}: must be a mapping")
        # A failover entry is held to every guard through each of its backends:
        # any of them may be the one that answers.
        parts = [(b, models[b]) for b in backend_names(model, entry, models)] or [(model, entry)]
        for part, raw_part in parts:
            if free and not is_free(raw_part):
                return (f"{name} is a free mix and model {part!r} is not priced at 0 "
                        "(a free mix never loads a paid key)")
            if require_zdr and raw_part.get("zdr") is not True:
                return f"--require-zdr: model {part!r} is not marked `zdr: true`"
        return None

    endpoints: dict[str, Endpoint] = {}
    dropped: list[tuple[str, str]] = []
    for model in pool:
        why = guard(model)
        if why is None:
            endpoint = build_endpoint(model, models[model], env, models=models)
            endpoint = build_endpoint(model, models[model], env,
                                      results.get(result_key(endpoint.host, endpoint.model)), models=models)
            # The proxy and every model behind it: the mix lists each host it may end up at.
            for part in (endpoint, *endpoint.backends):
                if part.host.lower() not in allowed:
                    why = (f"host allowlist: model {part.name!r} is at {part.host!r}, "
                           f"which is not in the hosts of mix {name!r} ({', '.join(sorted(allowed))})")
                elif local_only and not is_local_host(part.host):
                    why = f"LOCAL_ONLY: model {part.name!r} is at {part.host!r}, which is not this machine"
                if why is not None:
                    break
            if why is None and endpoint.backends and not endpoint.is_local:
                why = (f"model {model!r}: a failover entry must be a proxy on this machine, "
                       f"and {endpoint.host!r} is not")
        if why is not None:
            if model in fixed:
                raise ConfigError(why)  # a role's own model: refuse to start
            dropped.append((model, why))
            continue
        endpoints[model] = endpoint
    if not endpoints:
        raise ConfigError(f"mix {name!r}: no model is left after the guards: {dropped[0][1]}")

    rates = {m: refusal_rate(results.get(result_key(e.host, e.model))) for m, e in endpoints.items()}
    usable = list(endpoints)
    ladders: dict[str, tuple[str, ...]] = {}
    for slot in SLOTS:
        fit = [m for m in usable if slot != "executor" or endpoints[m].supports_tools]
        chosen = roles.get(slot)
        if chosen in (None, AUTO):
            chosen, how = _default_for(slot, fit, endpoints, rates, results)
            if chosen is None:
                raise ConfigError(f"mix {name!r}: no model can serve the {slot} role (it needs `supports_tools: true`)")
            assigned[slot] = how
        elif slot == "executor" and not endpoints[chosen].supports_tools:
            raise ConfigError(
                f"mix {name!r}: model {chosen!r} has `supports_tools: false` and cannot be the executor")
        ladders[slot] = (chosen, *order_by_refusal([m for m in fit if m != chosen], rates))
    return ActiveMix(name=name, free=free, hosts=allowed, endpoints=endpoints, ladders=ladders,
                     escalation=tuple(m for m in escalation if m in endpoints),
                     assigned=assigned, dropped=tuple(dropped))


def _default_for(slot: str, fit: list[str], endpoints: Mapping[str, Endpoint],
                 rates: Mapping[str, dict[str, Any] | None],
                 results: Mapping[str, dict[str, Any]]) -> tuple[str | None, str]:
    """The model a role gets when the mix does not name one (M3)."""
    if not fit:
        return None, ""
    if slot == "executor":
        scored = [(tool_accuracy(results.get(result_key(endpoints[m].host, endpoints[m].model))), m) for m in fit]
        scored = [(score, m) for score, m in scored if score is not None]
        if scored:
            best = max(score for score, _ in scored)
            return next(m for score, m in scored if score == best), "default: highest tool-call accuracy"
        return fit[0], "default: first model with tools (none is qualified)"
    ranked = [m for m in fit if rates.get(m)]
    if ranked:
        best = min(rates[m]["rate"] for m in ranked)
        return next(m for m in ranked if rates[m]["rate"] == best), "default: lowest refusal rate"
    return fit[0], "default: first model (none is qualified)"


def describe(active: ActiveMix) -> dict[str, Any]:
    """The mix for the settings panel. No key value is ever in it."""
    def row(endpoint: Endpoint) -> dict[str, Any]:
        return {
            "name": endpoint.name, "model": endpoint.model, "host": endpoint.host, "provider": endpoint.provider,
            "is_local": endpoint.is_local, "context_window": endpoint.context_window,
            "supports_tools": endpoint.supports_tools, "zdr": endpoint.zdr,
            "hosted_filtering": endpoint.hosted_filtering, "key": "set" if endpoint.api_key else "none",
            "price_in": endpoint.price_in, "price_out": endpoint.price_out,
            "profile": endpoint.profile is not None,
            "backends": [{"name": b.name, "model": b.model, "host": b.host, "is_local": b.is_local,
                          "price_in": b.price_in, "price_out": b.price_out, "zdr": b.zdr}
                         for b in endpoint.backends],
        }

    return {
        "name": active.name, "free": active.free, "hosts": sorted(active.hosts),
        "roles": [{"role": slot, **row(active.primary(slot)), "assigned_by": active.assigned.get(slot, "mixes.yaml"),
                   "ladder": list(active.ladders[slot])} for slot in SLOTS],
        "models": [row(e) for e in active.endpoints.values()],
        "dropped": [{"name": n, "reason": why} for n, why in active.dropped],
    }
