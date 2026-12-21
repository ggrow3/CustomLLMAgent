"""Model control from the UI (`ui.md` U14, `phase-10.md`).

The Models page changes which model serves a role, the ladders, the endpoint
list and the profiles of self-hosted models. Every change is made here, on the
server, and written to `config/mixes.local.yaml`; the shipped `mixes.yaml` is
never edited. "Reset to defaults" deletes the local file.

Rules that hold whatever the browser sends:

- a change is checked by resolving the mixes it touches with the guards this
  process runs under (host allowlist, `LOCAL_ONLY`, `--require-zdr`, the free
  mix rule). A change that breaks one is refused and the guard is named;
- no key value is accepted or returned. An endpoint names the environment
  variable that holds its key; the answer says only whether that variable is set;
- an endpoint on another machine needs an explicit confirmation, and is logged;
- `LOCAL_ONLY`, the cost cap and the safety tier can be tightened, never loosened;
- a profile is for a model the user runs (M8). It is refused for any other.

Every change is appended to the audit log under `DATA_DIR`.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

from app.config import PREFILL_ROLES, ROLE_ENV, ConfigError, NotAvailableYet, Settings, is_local_host
from app.mixes import (
    AUTO,
    FILTERING,
    IN_PROCESS,
    LATER_MIXES,
    LOCAL_FILE,
    SLOTS,
    ActiveMix,
    _merge,
    _read,
    build_endpoint,
    describe,
    is_free,
    load_qualifications,
    refusal_rate,
    resolve_mix,
    result_key,
    tool_accuracy,
)
from app.safety import TIERS

AUDIT_FILE = "model_audit.jsonl"
# What an endpoint entry may hold when it comes from the UI. There is no field for a key value.
ENTRY_FIELDS = (
    "provider", "base_url", "host", "model", "api_key_env", "context_window", "supports_tools",
    "supports_prefill", "price_in", "price_out", "price_cache_read", "zdr", "hosted_filtering",
)
PROFILE_FIELDS = ("system_variant", "sampling", "prefill")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
# An environment variable's name. A pasted key does not look like one.
_ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
_SECRET_WORDS = ("key", "token", "secret", "password", "authorization", "bearer", "credential")
_HEADER = (
    "# Written by the Models page of the UI. It is laid over mixes.yaml:\n"
    "# mappings are merged, anything else is replaced.\n"
    "# 'Reset to defaults' on that page deletes this file.\n"
)


class ControlError(Exception):
    """A change that is refused. `guard` names the rule that refused it."""

    def __init__(self, message: str, *, status: int = 400, guard: str | None = None, **extra: Any) -> None:
        super().__init__(message)
        self.status, self.guard, self.extra = status, guard, extra


def guard_of(message: str) -> str | None:
    """The guard a ConfigError from `resolve_mix` speaks of, by its name."""
    if message.startswith("host allowlist"):
        return "host allowlist"
    if message.startswith("LOCAL_ONLY"):
        return "LOCAL_ONLY"
    if message.startswith("--require-zdr"):
        return "--require-zdr"
    if "is a free mix" in message:
        return "free mix"
    if "a profile applies to self-hosted models only" in message:
        return "profile"
    return None


def _refused(exc: Exception) -> ControlError:
    guard = guard_of(str(exc))
    return ControlError(str(exc), status=403 if guard else 400, guard=guard)


# --- the two files ---------------------------------------------------------------


def local_path(settings: Settings) -> Path:
    return settings.mixes_file.with_name(LOCAL_FILE)


def _shape(data: Mapping[str, Any], path: Path) -> dict[str, Any]:
    for key in ("models", "mixes"):
        if not isinstance(data.get(key) or {}, dict):
            raise ConfigError(f"{path}: `{key}` must be a mapping")
    return {"models": dict(data.get("models") or {}), "mixes": dict(data.get("mixes") or {})}


def read_shipped(settings: Settings) -> dict[str, Any]:
    path = settings.mixes_file
    if not path.is_file():
        raise ConfigError(f"no mixes file at {path}")
    return _shape(_read(path), path)


def read_local(settings: Settings) -> dict[str, Any]:
    path = local_path(settings)
    if not path.is_file() or path == settings.mixes_file:
        return {"models": {}, "mixes": {}}
    return _shape(_read(path), path)


def merged(shipped: Mapping[str, Any], local: Mapping[str, Any]) -> dict[str, Any]:
    data = _merge(copy.deepcopy(dict(shipped)), copy.deepcopy(dict(local)))
    return {"models": data.get("models") or {}, "mixes": data.get("mixes") or {}}


def _prune(local: dict[str, Any]) -> dict[str, Any]:
    """Without the empty mappings a change leaves behind."""
    out: dict[str, Any] = {}
    for key in ("models", "mixes"):
        part = {name: value for name, value in (local.get(key) or {}).items() if value != {}}
        if part:
            out[key] = part
    return out


def write_local(settings: Settings, local: dict[str, Any]) -> None:
    """Write `mixes.local.yaml` in one step: a reader sees the old file or the new one."""
    import yaml

    path = local_path(settings)
    if path == settings.mixes_file:
        raise ControlError(f"{path.name} is the mixes file itself; it is not written from the UI", status=409)
    body = _prune(local)
    if not body:
        path.unlink(missing_ok=True)
        return
    text = _HEADER + yaml.safe_dump(body, sort_keys=False, allow_unicode=True)
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(text, encoding="utf-8")
    os.replace(scratch, path)


# --- reading -----------------------------------------------------------------------


def entry_host(raw: Any) -> str | None:
    """The host an entry's requests go to, without reading its key."""
    if not isinstance(raw, dict):
        return None
    from urllib.parse import urlparse

    base_url = str(raw.get("base_url") or "").strip()
    if base_url:
        return (urlparse(base_url).hostname or "").lower() or None
    named = str(raw.get("host") or "").strip().lower()
    if named:
        return named
    return "localhost" if str(raw.get("provider") or "") in IN_PROCESS else None


def _key_state(raw: Mapping[str, Any], env: Mapping[str, str]) -> str:
    name = str(raw.get("api_key_env") or "").strip()
    if not name:
        return "none"
    # Only whether the variable is set. Its value is not read into anything.
    return "present" if (env.get(name) or "").strip() else "missing"


def _checked(name: str, raw: Any) -> None:
    """Validate one entry's shape. The key is not needed for that, so it is not read."""
    stand_in = {}
    if isinstance(raw, dict) and str(raw.get("api_key_env") or "").strip():
        stand_in = {str(raw["api_key_env"]).strip(): "-"}
    build_endpoint(name, raw, stand_in)


def _profile_view(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    sampling = dict(raw.get("sampling") or {}) if isinstance(raw.get("sampling") or {}, dict) else {}
    for key, value in raw.items():
        if key not in PROFILE_FIELDS:
            sampling[key] = value
    sampling = {k: v for k, v in sampling.items() if v is not None}
    prefill = {k: v for k, v in (raw.get("prefill") or {}).items() if v is not None} \
        if isinstance(raw.get("prefill") or {}, dict) else {}
    variant = raw.get("system_variant") if isinstance(raw.get("system_variant"), str) else None
    if not (variant or "").strip() and not sampling and not prefill:
        return None
    return {"system_variant": variant or "", "sampling": sampling, "prefill": prefill}


def _uses(mix: Any, model: str) -> bool:
    if not isinstance(mix, dict):
        return False
    roles = mix.get("roles") if isinstance(mix.get("roles"), dict) else {}
    named = [*roles.values(), *(mix.get("ladder") or []), *(mix.get("escalation") or [])]
    return model in named


def mixes_using(data: Mapping[str, Any], model: str) -> list[str]:
    return [name for name, mix in data["mixes"].items() if _uses(mix, model)]


def _resolve(settings: Settings, name: str, data: Mapping[str, Any],
             results: Mapping[str, dict[str, Any]] | None = None) -> ActiveMix:
    s = settings
    return resolve_mix(
        name, s.mixes_file, s.env, data_dir=s.data_dir, local_only=s.local_only, require_zdr=s.require_zdr,
        role_models=s.role_models if name == s.mix else None, qualifications=results, data=data)


def overview(settings: Settings, ceiling: str) -> dict[str, Any]:
    """Everything the Models page shows. No key value is in it."""
    shipped, local = read_shipped(settings), read_local(settings)
    data = merged(shipped, local)
    results = load_qualifications(settings.data_dir)

    models = []
    for name, raw in data["models"].items():
        entry = raw if isinstance(raw, dict) else {}
        host = entry_host(entry)
        try:
            _checked(name, raw)
            error = None
        except ConfigError as exc:
            error = str(exc)
        result = results.get(result_key(host or "", str(entry.get("model") or "")))
        rate = refusal_rate(result)
        qualification = None
        if result:
            qualification = {
                "prompts": result.get("answered", 0), "enough": bool(rate),
                "refusal": rate, "hard": result.get("hard"), "soft": result.get("soft"),
                "tool_accuracy": tool_accuracy(result), "hosted_filtering": result.get("hosted_filtering"),
                "ts": result.get("ts"),
            }
        in_shipped, in_local = name in shipped["models"], name in local["models"]
        models.append({
            "name": name,
            "provider": str(entry.get("provider") or "openai_compatible"),
            "model": str(entry.get("model") or ""),
            "base_url": str(entry.get("base_url") or ""),
            "host": host,
            "is_local": bool(host) and is_local_host(host),
            "api_key_env": str(entry.get("api_key_env") or "") or None,
            "key": _key_state(entry, settings.env),
            "context_window": entry.get("context_window"),
            "supports_tools": entry.get("supports_tools", True),
            "supports_prefill": entry.get("supports_prefill", False),
            "price_in": entry.get("price_in"),
            "price_out": entry.get("price_out"),
            # A failover proxy: the models it answers from, preferred first. Set in the file only.
            "backends": list(entry.get("backends") or []),
            "free": is_free(entry),
            "zdr": entry.get("zdr", False),
            "hosted_filtering": str(entry.get("hosted_filtering") or "unknown"),
            "profile": _profile_view(entry.get("profile")),
            "source": "local" if not in_shipped else ("changed" if in_local else "shipped"),
            "removable": in_local and not in_shipped,
            "used_by": mixes_using(data, name),
            "error": error,
            "qualification": qualification,
        })

    mixes = []
    for name, raw in data["mixes"].items():
        mix = raw if isinstance(raw, dict) else {}
        roles = mix.get("roles") if isinstance(mix.get("roles"), dict) else {}
        row: dict[str, Any] = {
            "name": name,
            "description": str(mix.get("description") or ""),
            "free": name.startswith("free_"),
            "hosts": [str(h) for h in (mix.get("hosts") or [])] if isinstance(mix.get("hosts"), list) else [],
            "roles": {slot: (roles.get(slot) or AUTO) for slot in SLOTS},
            "ladder": list(mix.get("ladder") or []),
            "escalation": list(mix.get("escalation") or []),
            "available": name not in LATER_MIXES,
            "changed": name in local["mixes"],
            "active": name == settings.mix,
            # A role that PLANNER_MODEL (or the like) decides is not changed from here.
            "env_roles": {slot: ROLE_ENV[slot] for slot in settings.role_models} if name == settings.mix else {},
            "resolved": None,
            "error": None,
        }
        if name in LATER_MIXES:
            row["error"] = "not available yet"
        else:
            try:
                row["resolved"] = describe(_resolve(settings, name, data, results))
            except ConfigError as exc:
                row["error"] = str(exc)
        mixes.append(row)

    return {
        "file": str(settings.mixes_file),
        "local_file": str(local_path(settings)),
        "overridden": local_path(settings).is_file(),
        "active_mix": settings.mix,
        "slots": list(SLOTS),
        "prefill_roles": list(PREFILL_ROLES),
        "filtering": list(FILTERING),
        "guards": guards_view(settings, ceiling),
        "models": models,
        "mixes": mixes,
    }


def guards_view(settings: Settings, ceiling: str) -> dict[str, Any]:
    return {"local_only": settings.local_only, "require_zdr": settings.require_zdr,
            "max_cost_usd": settings.limits.max_cost_usd, "safety": ceiling,
            # Remote mode has no autonomous tier (`deployment-and-api.md` R1).
            "tiers": [t for t in TIERS if settings.deploy != "remote" or t != "autonomous"]}


def mix_options(settings: Settings) -> list[dict[str, Any]]:
    """The mixes the new-run form and the fork control offer."""
    try:
        data = merged(read_shipped(settings), read_local(settings))
    except ConfigError:
        return []
    results = load_qualifications(settings.data_dir)
    rows = []
    for name in data["mixes"]:
        row = {"value": name, "label": name, "free": name.startswith("free_"), "available": True,
               "error": None, "paid": False, "default": name == settings.mix}
        if name in LATER_MIXES:
            row |= {"available": False, "error": "not available yet"}
        else:
            try:
                active = _resolve(settings, name, data, results)
                # A failover model is local itself, but may answer from a hosted backend.
                row["paid"] = any(not e.is_local or any(not b.is_local for b in e.backends)
                                  for e in active.endpoints.values())
            except ConfigError as exc:
                row |= {"available": False, "error": str(exc)}
        rows.append(row)
    return rows


# --- checking a change ---------------------------------------------------------------


def _check(settings: Settings, before: Mapping[str, Any], after: Mapping[str, Any],
           touched: list[str], focus: str | None = None) -> None:
    """Refuse a change that breaks a guard in a mix it touches.

    `focus` is the mix the user is editing: it must resolve after the change.
    Another touched mix blocks the change only when the change is what breaks
    it; a mix that did not resolve before (a placeholder, a key that is not
    set) is left as it was.
    """
    results = load_qualifications(settings.data_dir)
    for name in touched:
        if name in LATER_MIXES or name not in after["mixes"]:
            continue
        try:
            was: ActiveMix | None = _resolve(settings, name, before, results) if name in before["mixes"] else None
        except ConfigError:
            was = None
        try:
            now = _resolve(settings, name, after, results)
        except ConfigError as exc:
            if was is not None or name == focus or name == settings.mix:
                raise _refused(exc) from exc
            continue
        # In the file, a ladder model that breaks a guard is dropped. From the
        # UI it is refused, so that what the page shows is what a run uses.
        already = {model for model, _ in was.dropped} if was is not None else set()
        for model, why in now.dropped:
            if model not in already:
                raise ControlError(why, status=403, guard=guard_of(why))


def _mix_for_edit(settings: Settings, data: Mapping[str, Any], mix: str) -> None:
    if mix in LATER_MIXES:
        raise ControlError(f"mix {mix!r}: not available yet", status=400)
    if mix not in data["mixes"] or not isinstance(data["mixes"][mix], dict):
        raise ControlError(f"no mix {mix!r}", status=404)


def _names_list(value: Any, what: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ControlError(f"{what} must be a list of model names")
    return list(dict.fromkeys(value))


# --- changes ------------------------------------------------------------------------


def set_role(settings: Settings, mix: str, role: Any, model: Any) -> dict[str, Any]:
    """Give a role of a mix another model (or `auto`). Returns the audit detail."""
    shipped, local = read_shipped(settings), read_local(settings)
    before = merged(shipped, local)
    _mix_for_edit(settings, before, mix)
    if role not in SLOTS:
        raise ControlError(f"role must be one of {', '.join(SLOTS)}")
    if not isinstance(model, str) or (model != AUTO and model not in before["models"]):
        raise ControlError(f"no model {model!r} under `models`")
    if mix == settings.mix and role in settings.role_models:
        raise ControlError(
            f"{ROLE_ENV[role]} is set in the environment and decides the {role} role of {mix}; "
            "unset it to choose the model here", status=409, guard="env")
    was = (before["mixes"][mix].get("roles") or {}).get(role) or AUTO
    local["mixes"].setdefault(mix, {}).setdefault("roles", {})[role] = model
    _check(settings, before, merged(shipped, local), [mix], focus=mix)
    write_local(settings, local)
    return {"mix": mix, "role": role, "from": was, "to": model}


def set_ladder(settings: Settings, mix: str, ladder: Any, escalation: Any = None) -> dict[str, Any]:
    shipped, local = read_shipped(settings), read_local(settings)
    before = merged(shipped, local)
    _mix_for_edit(settings, before, mix)
    detail: dict[str, Any] = {"mix": mix}
    target = local["mixes"].setdefault(mix, {})
    if ladder is not None:
        target["ladder"] = _names_list(ladder, "ladder")
        detail |= {"ladder": target["ladder"]}
    if escalation is not None:
        target["escalation"] = _names_list(escalation, "escalation")
        detail |= {"escalation": target["escalation"]}
    if len(detail) == 1:
        raise ControlError("send `ladder`, `escalation` or both")
    try:
        _check(settings, before, merged(shipped, local), [mix], focus=mix)
    except ConfigError as exc:
        raise _refused(exc) from exc
    write_local(settings, local)
    return detail


def _entry_from(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ControlError("an endpoint is a JSON object")
    unknown = sorted(set(body) - set(ENTRY_FIELDS) - {"confirm_remote"})
    if unknown:
        if any(word in name.lower() for name in unknown for word in _SECRET_WORDS):
            raise ControlError(
                "a key value is never accepted here: put the key in the environment and name "
                "its variable in `api_key_env`", guard="key")
        if "profile" in unknown:
            raise ControlError("a profile is changed with its own request, for self-hosted models only")
        raise ControlError(f"unknown field(s): {', '.join(unknown)}")
    entry = {name: body[name] for name in ENTRY_FIELDS if name in body}
    key_env = entry.get("api_key_env")
    if key_env in ("", None):
        if "api_key_env" in entry:
            entry["api_key_env"] = None
    elif not isinstance(key_env, str) or not _ENV_NAME.match(key_env):
        # The value is not repeated: it may be a key that was pasted by mistake.
        raise ControlError(
            "`api_key_env` is the NAME of an environment variable (capitals, digits and _), "
            "never the key itself", guard="key")
    for name in ("base_url", "host", "model", "provider", "hosted_filtering"):
        if name in entry and entry[name] is not None:
            if not isinstance(entry[name], str):
                raise ControlError(f"{name} must be text")
            entry[name] = entry[name].strip()
    return entry


def put_endpoint(settings: Settings, name: str, body: Any) -> dict[str, Any]:
    """Add an endpoint, or change one. A host on another machine needs `confirm_remote`."""
    if not isinstance(name, str) or not _NAME.match(name):
        raise ControlError("an endpoint's name is letters, digits, `_`, `.` and `-`")
    entry = _entry_from(body)
    confirmed = isinstance(body, dict) and body.get("confirm_remote") is True
    shipped, local = read_shipped(settings), read_local(settings)
    before = merged(shipped, local)
    existed = name in before["models"]
    old_host = entry_host(before["models"].get(name))
    local["models"][name] = {**(local["models"].get(name) or {}), **entry}
    after = merged(shipped, local)
    try:
        _checked(name, after["models"][name])
    except ConfigError as exc:
        raise _refused(exc) from exc
    host = entry_host(after["models"][name]) or ""
    remote = not is_local_host(host)
    if remote and settings.local_only:
        raise ControlError(f"LOCAL_ONLY: {host!r} is not this machine", status=403, guard="LOCAL_ONLY")
    if remote and host != old_host and not confirmed:
        raise ControlError(
            f"{host} is not this machine: prompts and files sent to this endpoint leave it. "
            "Confirm to add it.", status=409, guard="confirm", needs_confirm=True, host=host)
    _check(settings, before, after, mixes_using(after, name))
    write_local(settings, local)
    raw = after["models"][name]
    return {"endpoint": name, "action": "changed" if existed else "added", "host": host,
            "model": raw.get("model"), "remote": remote, "confirmed": bool(remote and host != old_host),
            "api_key_env": raw.get("api_key_env") or None,
            "fields": sorted(entry)}


def remove_endpoint(settings: Settings, name: str) -> dict[str, Any]:
    shipped, local = read_shipped(settings), read_local(settings)
    if name in shipped["models"]:
        raise ControlError(
            f"{name} is defined in {settings.mixes_file.name}; 'Reset to defaults' takes back changes to it, "
            "and it is removed in that file", status=409)
    if name not in local["models"]:
        raise ControlError(f"no endpoint {name!r}", status=404)
    host = entry_host(local["models"][name])
    del local["models"][name]
    used = mixes_using(merged(shipped, local), name)
    if used:
        raise ControlError(f"{name} is used by {', '.join(used)}; take it out of there first", status=409)
    write_local(settings, local)
    return {"endpoint": name, "host": host}


def _profile_from(body: Any) -> dict[str, Any] | None:
    if body is None:
        return None
    if not isinstance(body, dict):
        raise ControlError("a profile is a JSON object, or null to remove it")
    unknown = sorted(set(body) - set(PROFILE_FIELDS))
    if unknown:
        raise ControlError(f"unknown profile field(s): {', '.join(unknown)}")
    variant = body.get("system_variant")
    if variant is not None and not isinstance(variant, str):
        raise ControlError("system_variant must be text")
    sampling, prefill = body.get("sampling") or {}, body.get("prefill") or {}
    if not isinstance(sampling, dict) or not isinstance(prefill, dict):
        raise ControlError("sampling and prefill are objects")
    for key, value in sampling.items():
        if key in PROFILE_FIELDS or isinstance(value, (dict, list)) or value is None:
            raise ControlError(f"sampling.{key} must be a single value")
    return {"system_variant": (variant or "").strip() or None,
            "sampling": dict(sampling), "prefill": {k: v for k, v in prefill.items() if v not in ("", None)}}


def set_profile(settings: Settings, name: str, body: Any) -> dict[str, Any]:
    """Set or remove a self-hosted model's profile (M8)."""
    shipped, local = read_shipped(settings), read_local(settings)
    before = merged(shipped, local)
    if name not in before["models"] or not isinstance(before["models"][name], dict):
        raise ControlError(f"no endpoint {name!r}", status=404)
    host = entry_host(before["models"][name]) or ""
    if not is_local_host(host):
        # Checked here, whatever the page showed: these techniques are for a model the user runs.
        raise ControlError(
            f"model {name!r}: a profile applies to self-hosted models only, and this model is at {host!r}",
            status=403, guard="profile")
    profile = _profile_from(body)
    old = before["models"][name].get("profile")
    old = old if isinstance(old, dict) else {}
    if profile is None:
        written: Any = None
    else:
        # A null takes a shipped key out: the two files are merged key by key.
        written = {key: None for key in old if key not in PROFILE_FIELDS}
        written["system_variant"] = profile["system_variant"]
        for part in ("sampling", "prefill"):
            gone = {key: None for key in (old.get(part) or {}) if key not in profile[part]} \
                if isinstance(old.get(part) or {}, dict) else {}
            written[part] = {**gone, **profile[part]}
    local["models"].setdefault(name, {})["profile"] = written
    after = merged(shipped, local)
    try:
        _checked(name, after["models"][name])
    except ConfigError as exc:
        raise _refused(exc) from exc
    _check(settings, before, after, mixes_using(after, name))
    write_local(settings, local)
    return {"endpoint": name, "host": host, "profile": "removed" if profile is None else "set",
            "system_variant": bool(profile and profile["system_variant"]),
            "sampling": sorted(profile["sampling"]) if profile else [],
            "prefill": sorted(profile["prefill"]) if profile else []}


def reset(settings: Settings) -> dict[str, Any]:
    """Delete `mixes.local.yaml`: the shipped mixes apply again."""
    path = local_path(settings)
    if path == settings.mixes_file or not path.is_file():
        return {"removed": False}
    shipped = read_shipped(settings)
    if settings.mix is not None:
        try:
            _resolve(settings, settings.mix, shipped)
        except (ConfigError, NotAvailableYet) as exc:
            raise ControlError(
                f"this server runs on the mix {settings.mix!r}, which does not resolve from "
                f"{settings.mixes_file.name} alone ({exc}). Start the server on another mix to reset.",
                status=409, guard=guard_of(str(exc))) from exc
    path.unlink()
    return {"removed": True, "file": path.name}


# --- tightening the process guards -------------------------------------------------


def tighten(settings: Settings, ceiling: str, body: Any) -> tuple[Settings, str, dict[str, Any]]:
    """LOCAL_ONLY, the cost cap and the safety tier: stricter, never looser.

    Returns the new settings, the new safety ceiling and what changed. The
    change lasts for this server process; `.env` and the command line decide
    again at the next start.
    """
    if not isinstance(body, dict) or not body:
        raise ControlError("send `local_only`, `max_cost_usd` or `safety`")
    unknown = sorted(set(body) - {"local_only", "max_cost_usd", "safety"})
    if unknown:
        raise ControlError(f"{', '.join(unknown)}: not a guard that is changed here")
    changed: dict[str, Any] = {}
    if "local_only" in body:
        want = body["local_only"]
        if not isinstance(want, bool):
            raise ControlError("local_only is true or false")
        if settings.local_only and not want:
            raise ControlError("LOCAL_ONLY is on and is only turned off in .env, with a restart",
                               status=403, guard="LOCAL_ONLY")
        if want and not settings.local_only:
            strict = replace(settings, local_only=True)
            if settings.mix is not None:
                try:
                    _resolve(strict, settings.mix, merged(read_shipped(settings), read_local(settings)))
                except ConfigError as exc:
                    raise ControlError(
                        f"the active mix {settings.mix!r} does not run under LOCAL_ONLY: {exc}",
                        status=409, guard="LOCAL_ONLY") from exc
            elif not settings.endpoint.is_local:
                raise ControlError(
                    f"the endpoint from .env is at {settings.endpoint.host!r}, which is not this machine; "
                    "LOCAL_ONLY would stop every run", status=409, guard="LOCAL_ONLY")
            else:
                # As at the start: a ladder entry on another machine is no longer a reroute target.
                strict = replace(strict, ladder=tuple(e for e in settings.ladder if e.is_local))
            embed = settings.embed
            if embed is not None:
                from urllib.parse import urlparse

                embed_host = urlparse(embed.base_url).hostname or ""
                if not is_local_host(embed_host):
                    raise ControlError(
                        f"the embedding endpoint is at {embed_host!r}, which is not this machine; "
                        "set LOCAL_ONLY in .env and restart", status=409, guard="LOCAL_ONLY")
            settings = strict
            changed["local_only"] = True
    if "max_cost_usd" in body:
        want, now = body["max_cost_usd"], settings.limits.max_cost_usd
        if want is None:
            if now is not None:
                raise ControlError(f"the cost cap is ${now:g} and is only removed in .env, with a restart",
                                   status=403, guard="MAX_COST_USD")
        elif isinstance(want, bool) or not isinstance(want, (int, float)) or want < 0:
            raise ControlError("max_cost_usd is a number that is not negative")
        elif now is not None and want > now:
            raise ControlError(f"the cost cap is ${now:g}; it can be lowered here, and is only raised in .env",
                               status=403, guard="MAX_COST_USD")
        elif want != now:
            settings = replace(settings, limits=replace(settings.limits, max_cost_usd=float(want)))
            changed["max_cost_usd"] = {"from": now, "to": float(want)}
    if "safety" in body:
        want = body["safety"]
        if want not in TIERS:
            raise ControlError(f"unknown safety tier {want!r}")
        if TIERS.index(want) > TIERS.index(ceiling):
            raise ControlError(f"this server allows up to --safety {ceiling}; a looser tier needs the command line",
                               status=403, guard="safety")
        if want != ceiling:
            changed["safety"] = {"from": ceiling, "to": want}
            ceiling = want
    return settings, ceiling, changed


# --- the audit log -------------------------------------------------------------------


class Audit:
    """Model-control changes, one JSON object per line under DATA_DIR. Never a key value."""

    def __init__(self, data_dir: Path) -> None:
        self.path = data_dir / AUDIT_FILE

    def add(self, user: str, action: str, detail: dict[str, Any]) -> dict[str, Any]:
        row = {"ts": time.time(), "user": user, "action": action, "detail": detail}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def rows(self, limit: int = 200) -> list[dict[str, Any]]:
        """Newest first."""
        if not self.path.is_file():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows[::-1][:limit]
