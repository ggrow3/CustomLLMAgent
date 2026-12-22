"""Settings, loaded from the environment (and `.env`)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

from dotenv import load_dotenv

CURRENT_PHASE = 13


class ConfigError(Exception):
    """A setting is missing, malformed or not available yet."""


class NotAvailableYet(ConfigError):
    """A flag or env var belongs to a later phase."""

    def __init__(self, name: str) -> None:
        super().__init__(f"{name}: not available yet")
        self.name = name


# Env vars introduced by later phases. Setting one now is an error, so a
# setting can never be silently ignored.
_LATER_ENV: tuple[str, ...] = ()

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_local_host(host: str | None) -> bool:
    return (host or "").lower() in _LOCAL_HOSTS


# The roles a prefill may be applied to: prose only (`models-and-content.md` M8).
PREFILL_ROLES = ("writer", "synthesiser")


@dataclass(frozen=True)
class Profile:
    """A self-hosted model's profile (M8). Static per model, so the system
    prompt at index 0 is the same in every run."""

    system_variant: str | None = None  # a neutral role phrasing, put before the role instructions
    sampling: tuple[tuple[str, Any], ...] = ()  # temperature, top_p and whatever else the server takes
    prefill: tuple[tuple[str, str], ...] = ()  # role -> the start of the reply

    def prefill_for(self, role: str) -> str | None:
        return dict(self.prefill).get(role)


@dataclass(frozen=True)
class Endpoint:
    """One model (`models-and-content.md` M2)."""

    base_url: str
    model: str
    api_key: str | None
    context_window: int
    price_in: float | None = None  # USD per million input tokens
    price_out: float | None = None  # USD per million output tokens
    # USD per million input tokens read from the provider's prompt cache. None:
    # not known, so cached tokens are priced as ordinary input and no saving is claimed.
    price_cache_read: float | None = None
    # From Phase 9 a model is an entry in config/mixes.yaml; these are its other fields.
    name: str = ""  # the entry's name in mixes.yaml; empty for the endpoint from .env
    provider: str = "openai_compatible"
    supports_tools: bool = True
    supports_prefill: bool = False
    zdr: bool = False
    hosted_filtering: str = "unknown"  # none | unknown | yes; set by qualification
    profile: Profile | None = None
    # Where a provider without a base_url of its own sends its requests.
    host_name: str | None = None
    # Failover (`phase-11.md`): this endpoint is a local proxy, and these are
    # the models that may answer through it, the preferred one first. Each is
    # priced at its own rates. Empty for an ordinary model.
    backends: tuple["Endpoint", ...] = ()

    @property
    def host(self) -> str:
        host = self.host_name or urlparse(self.base_url).hostname
        if not host:
            raise ConfigError(f"BASE_URL has no host: {self.base_url!r}")
        return host

    @property
    def is_local(self) -> bool:
        return is_local_host(self.host)

    @property
    def priced(self) -> bool:
        return self.price_in is not None and self.price_out is not None


@dataclass(frozen=True)
class Limits:
    max_steps: int = 30
    max_tool_retries: int = 3
    max_cost_usd: float | None = None
    max_output_tokens: int = 4096
    tool_output_limit: int = 8000
    max_replans: int = 2
    max_reroutes: int = 3
    # How many times the Monitor may move a stalled role to a stronger model (G3).
    max_escalations: int = 2
    # Below this, a reported confidence is acted on by a run with `confidence` on (`metacognition.md` G7).
    confidence_threshold: float = 0.5
    # Writing: how many times the critic may send a draft back (`phase-08.md`).
    max_revisions: int = 2


@dataclass(frozen=True)
class WebSettings:
    """Where Research finds and reads pages (`phase-07.md`)."""

    searxng_url: str = "http://localhost:8080"
    # 0: off (the default, `models-and-content.md` M7), 1: moderate, 2: strict.
    safesearch: int = 0
    engines: tuple[str, ...] = ()  # empty: the SearXNG instance's own defaults
    crawl4ai_url: str = "http://localhost:11235"
    crawl4ai_token: str | None = None  # a secret: never shown, logged or returned
    cache_ttl_hours: float = 24.0
    max_branches: int = 4
    page_chars: int = 12_000  # how much of a fetched page a model is given
    timeout: float = 60.0


@dataclass(frozen=True)
class EmbedSettings:
    """The embedding model memory recall uses (`models-and-content.md` M2)."""

    base_url: str
    model: str
    api_key: str | None = None  # the main endpoint's key, only when it is the same host

    @property
    def host(self) -> str:
        return urlparse(self.base_url).hostname or ""


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    endpoint: Endpoint
    limits: Limits = field(default_factory=Limits)
    safety: str = "safe"
    content_policy: str = "open"
    user_id: str = "local"
    sandbox_image: str = "agent-sandbox:latest"
    shell_timeout: float = 120.0
    test_command: str | None = None
    metacognition: str = "light"
    # More endpoints a role can be rerouted to after a refusal, in order
    # (`models-and-content.md` M5). From LADDER_<n>_* in `.env`.
    ladder: tuple[Endpoint, ...] = ()
    # Optional local judge model for weakened prose. None: not checked.
    judge: Endpoint | None = None
    # A role's soft-refusal rate above this reroutes it. Per-role values win.
    soft_tolerance: float = 0.5
    soft_tolerance_by_role: dict[str, float] = field(default_factory=dict)
    web: WebSettings = field(default_factory=WebSettings)
    # --no-web: Research makes no search or fetch request at all.
    no_web: bool = False
    # Memory recall is semantic with an embedding model, and matches words without one.
    embed: EmbedSettings | None = None
    # User-provided notes and style guides. Writing reads them and never writes there.
    references_dir: Path = field(default_factory=lambda: Path("references").resolve())
    styles_file: Path = field(default_factory=lambda: Path("config/styles.yaml").resolve())
    # The rules --content-policy custom adds to the system prompt.
    policy_file: Path = field(default_factory=lambda: Path("policy.yaml").resolve())
    # --- model mixes (Phase 9) ---
    # The active mix from config/mixes.yaml. None: the one endpoint from .env serves every role.
    mix: str | None = None
    mixes_file: Path = field(default_factory=lambda: Path("config/mixes.yaml").resolve())
    # LOCAL_ONLY: no model or embedding request leaves this machine (A10).
    local_only: bool = False
    # --require-zdr: only endpoints marked `zdr: true` are used.
    require_zdr: bool = False
    # PLANNER_MODEL / EXECUTOR_MODEL / WRITER_MODEL: a model name from mixes.yaml per role.
    role_models: dict[str, str] = field(default_factory=dict)
    # A 429 is retried this many times, waiting longer each time, before the next model is tried.
    rate_limit_retries: int = 2
    rate_limit_backoff: float = 1.0
    # The environment a mix reads its keys from, by the names in `api_key_env`.
    # A key is read only for a model of the mix that is being used.
    env: dict[str, str] = field(default_factory=dict, repr=False, compare=False)
    # --- storage (Phase 11) ---
    # Where checkpoints and the memory store live. Run data stays under data_dir either way.
    db_backend: str = field(default_factory=lambda: default_database()[0])
    # Holds a password: never shown, logged or sent to the UI.
    postgres_uri: str | None = field(default_factory=lambda: default_database()[1], repr=False)
    # --- remote deployment (Phase 13) ---
    # local: this machine only, one user. remote: a server others sign in to.
    deploy: str = "local"
    # How users sign in to a remote server: password or oidc. None: not set.
    auth_mode: str | None = None
    # The https address users reach a remote server at (the bundled Caddy proxy serves it).
    public_url: str | None = None
    users_file: Path = field(default_factory=lambda: Path("config/users.yaml").resolve())
    oidc_issuer: str | None = None
    oidc_client_id: str | None = None
    oidc_client_secret: str | None = field(default=None, repr=False)
    # --- telemetry (Phase 12) ---
    # Where the local Phoenix container listens. None: no traces are produced.
    # Only a URL on this machine is accepted (app/telemetry.py).
    phoenix_url: str | None = None
    # MCP servers and the classification of their tools.
    mcp_file: Path = field(default_factory=lambda: Path("config/mcp.json").resolve())

    def tolerance_for(self, role: str) -> float:
        return self.soft_tolerance_by_role.get(role, self.soft_tolerance)


def _threshold(env: dict[str, str], default: float) -> float:
    value = _num(env, "CONFIDENCE_THRESHOLD", float, default)
    if value > 1:
        raise ConfigError(f"CONFIDENCE_THRESHOLD must be between 0 and 1, got {value:g}")
    return value


def _num(env: dict[str, str], name: str, kind: type, default=None):
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = kind(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if value < 0:
        raise ConfigError(f"{name} must not be negative, got {raw!r}")
    return value


def check_env_available(env: dict[str, str]) -> None:
    """Reject env vars that belong to later phases."""
    for name in _LATER_ENV:
        if (env.get(name) or "").strip():
            raise NotAvailableYet(name)


DB_BACKENDS = ("sqlite", "postgres")


def load_database(env: Mapping[str, str]) -> tuple[str, str | None]:
    """(DB_BACKEND, POSTGRES_URI). The URI is None unless the backend is postgres."""
    backend = (env.get("DB_BACKEND") or "sqlite").strip().lower()
    uri = (env.get("POSTGRES_URI") or "").strip() or None
    if backend not in DB_BACKENDS:
        raise ConfigError(f"DB_BACKEND is one of {', '.join(DB_BACKENDS)}, got {backend!r}")
    if backend == "postgres":
        if uri is None:
            raise ConfigError(
                "DB_BACKEND=postgres needs POSTGRES_URI, for example "
                "postgresql://agent:<password>@127.0.0.1:5433/agent (docker compose up -d postgres)")
        if not uri.startswith(("postgresql://", "postgres://")):
            raise ConfigError("POSTGRES_URI must start with postgresql://")
        return backend, uri
    if uri is not None:
        # A setting is never silently ignored.
        raise ConfigError("POSTGRES_URI is set but DB_BACKEND is not postgres; set DB_BACKEND=postgres or remove it")
    return backend, None


def default_database() -> tuple[str, str | None]:
    """The database of this process's environment, for code that is not handed Settings."""
    return load_database(os.environ)


# The UI's settings page writes here; `.env` is never edited (`ui.md` U14).
OVERRIDE_FILE = "settings.local.json"
OVERRIDE_KEYS = {
    "base_url": "BASE_URL",
    "model": "MODEL",
    "context_window": "CONTEXT_WINDOW",
    "price_in": "PRICE_IN",
    "price_out": "PRICE_OUT",
}


def read_overrides(data_dir: Path) -> dict[str, object]:
    path = data_dir / OVERRIDE_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc
    return {k: v for k, v in data.items() if k in OVERRIDE_KEYS}


def write_overrides(data_dir: Path, values: dict[str, object]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    kept = {k: v for k, v in values.items() if k in OVERRIDE_KEYS}
    (data_dir / OVERRIDE_FILE).write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")


_LADDER_NAME = re.compile(r"^LADDER_(\d+)_(.+)$")
_LADDER_FIELDS = ("BASE_URL", "MODEL", "API_KEY_ENV", "CONTEXT_WINDOW", "PRICE_IN", "PRICE_OUT")
TOLERANCE_ROLES = ("planner", "executor", "researcher", "writer", "synthesiser", "critic")


def load_ladder(env: dict[str, str]) -> tuple[Endpoint, ...]:
    """The reroute ladder: LADDER_<n>_* entries, in the order of their numbers.

    A key is never written in a ladder entry: LADDER_<n>_API_KEY_ENV names the
    environment variable that holds it.
    """
    numbers: set[int] = set()
    for name, value in env.items():
        found = _LADDER_NAME.match(name)
        if not found or not (value or "").strip():
            continue
        if found.group(2) not in _LADDER_FIELDS:
            raise ConfigError(f"{name}: unknown ladder setting (known: {', '.join(_LADDER_FIELDS)})")
        numbers.add(int(found.group(1)))
    ladder = []
    for n in sorted(numbers):
        def get(field_name: str) -> str:
            return (env.get(f"LADDER_{n}_{field_name}") or "").strip()

        if not get("BASE_URL") or not get("MODEL"):
            raise ConfigError(f"LADDER_{n}_BASE_URL and LADDER_{n}_MODEL are both required")
        window = _num(env, f"LADDER_{n}_CONTEXT_WINDOW", int)
        if not window:
            raise ConfigError(f"LADDER_{n}_CONTEXT_WINDOW is required (the model's context size in tokens)")
        key = None
        if get("API_KEY_ENV"):
            key = (env.get(get("API_KEY_ENV")) or "").strip() or None
            if key is None:
                raise ConfigError(f"LADDER_{n}_API_KEY_ENV names {get('API_KEY_ENV')}, which is not set")
        endpoint = Endpoint(get("BASE_URL"), get("MODEL"), key, window,
                            _num(env, f"LADDER_{n}_PRICE_IN", float), _num(env, f"LADDER_{n}_PRICE_OUT", float))
        try:
            endpoint.host
        except ConfigError as exc:
            raise ConfigError(f"LADDER_{n}_BASE_URL has no host: {get('BASE_URL')!r}") from exc
        ladder.append(endpoint)
    return tuple(ladder)


def load_judge(env: dict[str, str]) -> Endpoint | None:
    """The optional judge model for weakened prose. It must run on this machine:
    the refusal detector never calls a remote host (`models-and-content.md` M4)."""
    base_url = (env.get("JUDGE_BASE_URL") or "").strip()
    model = (env.get("JUDGE_MODEL") or "").strip()
    if not base_url and not model:
        return None
    if not base_url or not model:
        raise ConfigError("JUDGE_BASE_URL and JUDGE_MODEL are both required to use a judge model")
    window = _num(env, "JUDGE_CONTEXT_WINDOW", int)
    if not window:
        raise ConfigError("JUDGE_CONTEXT_WINDOW is required (the judge model's context size in tokens)")
    judge = Endpoint(base_url, model, None, window)
    if not judge.is_local:
        raise ConfigError(
            f"JUDGE_BASE_URL must be a localhost address, got host {judge.host!r}: "
            "refusal detection never sends a reply to another machine")
    return judge


def load_web(env: dict[str, str]) -> WebSettings:
    """Where Research searches and fetches. All of it has a default for a local docker compose."""
    defaults = WebSettings()
    safesearch = _num(env, "SEARXNG_SAFESEARCH", int, defaults.safesearch)
    if safesearch not in (0, 1, 2):
        raise ConfigError(f"SEARXNG_SAFESEARCH is 0 (off), 1 (moderate) or 2 (strict), got {safesearch}")
    branches = _num(env, "RESEARCH_MAX_BRANCHES", int, defaults.max_branches)
    if not 1 <= branches <= 16:
        raise ConfigError(f"RESEARCH_MAX_BRANCHES is from 1 to 16, got {branches}")
    urls = {}
    for name, default in (("SEARXNG_URL", defaults.searxng_url), ("CRAWL4AI_URL", defaults.crawl4ai_url)):
        urls[name] = (env.get(name) or "").strip() or default
        if not urls[name].startswith(("http://", "https://")):
            raise ConfigError(f"{name} must start with http:// or https://")
    return WebSettings(
        searxng_url=urls["SEARXNG_URL"],
        safesearch=safesearch,
        engines=tuple(e.strip() for e in (env.get("SEARXNG_ENGINES") or "").split(",") if e.strip()),
        crawl4ai_url=urls["CRAWL4AI_URL"],
        crawl4ai_token=(env.get("CRAWL4AI_API_TOKEN") or "").strip() or None,
        cache_ttl_hours=_num(env, "WEB_CACHE_TTL_HOURS", float, defaults.cache_ttl_hours),
        max_branches=branches,
    )


def load_embed(env: dict[str, str], endpoint: Endpoint) -> EmbedSettings | None:
    base_url, model = (env.get("EMBED_BASE_URL") or "").strip(), (env.get("EMBED_MODEL") or "").strip()
    if not base_url and not model:
        return None
    if not base_url or not model:
        raise ConfigError("EMBED_BASE_URL and EMBED_MODEL are both required to use an embedding model")
    if not base_url.startswith(("http://", "https://")):
        raise ConfigError("EMBED_BASE_URL must start with http:// or https://")
    embed = EmbedSettings(base_url, model)
    if not embed.host:
        raise ConfigError(f"EMBED_BASE_URL has no host: {base_url!r}")
    # A key is sent only to the host it was configured for.
    return EmbedSettings(base_url, model, endpoint.api_key if embed.host == endpoint.host else None)


# The three roles a mix assigns, and the env var that overrides each.
ROLE_ENV = {"planner": "PLANNER_MODEL", "executor": "EXECUTOR_MODEL", "writer": "WRITER_MODEL"}


def _flag(env: dict[str, str], name: str) -> bool:
    raw = (env.get(name) or "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    raise ConfigError(f"{name} is true or false, got {raw!r}")


def _local_ladder(ladder: tuple[Endpoint, ...], local_only: bool) -> tuple[Endpoint, ...]:
    """With LOCAL_ONLY a ladder entry on another machine is never a reroute target."""
    return tuple(e for e in ladder if e.is_local) if local_only else ladder


def _fraction(env: dict[str, str], name: str, default: float | None) -> float | None:
    value = _num(env, name, float, default)
    if value is not None and value > 1:
        raise ConfigError(f"{name} is a rate from 0 to 1, got {value}")
    return value


def load_settings(
    env: dict[str, str] | None = None,
    *,
    safety: str = "safe",
    content_policy: str = "open",
    user_id: str = "local",
    dotenv: bool = True,
    metacognition: str = "light",
    no_web: bool = False,
    mix: str | None = None,
    require_zdr: bool = False,
    deploy: str = "local",
) -> Settings:
    if env is None:
        if dotenv:
            load_dotenv()
        env = dict(os.environ)
    check_env_available(env)
    env = dict(env)
    database = load_database(env)
    data_dir = Path((env.get("DATA_DIR") or "./data").strip()).resolve()
    for key, value in read_overrides(data_dir).items():
        env[OVERRIDE_KEYS[key]] = "" if value is None else str(value)

    mix = (mix or env.get("AGENT_MIX") or "").strip() or None
    local_only = _flag(env, "LOCAL_ONLY")
    role_models = {role: env[name].strip() for role, name in ROLE_ENV.items() if (env.get(name) or "").strip()}
    mixes_file = Path((env.get("MIXES_FILE") or "config/mixes.yaml").strip()).resolve()
    if mix is None:
        if role_models:
            raise ConfigError(
                f"{ROLE_ENV[next(iter(role_models))]} names a model from mixes.yaml and needs a mix: "
                "set AGENT_MIX or pass --mix")
        if require_zdr:
            raise ConfigError(
                "--require-zdr: the endpoint from .env carries no zero-data-retention mark; "
                "use a mix (--mix) whose models are marked `zdr: true` in config/mixes.yaml")
        base_url = (env.get("BASE_URL") or "").strip()
        model = (env.get("MODEL") or "").strip()
        if not base_url:
            raise ConfigError("BASE_URL is required")
        if not model:
            raise ConfigError("MODEL is required")
        context_window = _num(env, "CONTEXT_WINDOW", int)
        if not context_window:
            # A missing context window is a config error, never a default.
            raise ConfigError("CONTEXT_WINDOW is required (the model's context size in tokens)")

        endpoint = Endpoint(
            base_url=base_url,
            model=model,
            api_key=(env.get("API_KEY") or "").strip() or None,
            context_window=context_window,
            price_in=_num(env, "PRICE_IN", float),
            price_out=_num(env, "PRICE_OUT", float),
        )
        endpoint.host  # validate early
        if local_only and not endpoint.is_local:
            raise ConfigError(
                f"LOCAL_ONLY is set and BASE_URL is at {endpoint.host!r}, which is not this machine")
    else:
        # The mix decides the models. API_KEY from .env is not read: every
        # model names its own key variable, and only the active mix's are read.
        from app.mixes import resolve_mix

        active = resolve_mix(
            mix, mixes_file, env, data_dir=data_dir, local_only=local_only, require_zdr=require_zdr,
            role_models=role_models)
        endpoint = active.primary("planner")
    defaults = Limits()
    limits = Limits(
        max_steps=_num(env, "MAX_STEPS", int, defaults.max_steps),
        max_tool_retries=_num(env, "MAX_TOOL_RETRIES", int, defaults.max_tool_retries),
        max_cost_usd=_num(env, "MAX_COST_USD", float),
        max_output_tokens=_num(env, "MAX_OUTPUT_TOKENS", int, defaults.max_output_tokens),
        tool_output_limit=_num(env, "TOOL_OUTPUT_LIMIT", int, defaults.tool_output_limit),
        max_replans=_num(env, "MAX_REPLANS", int, defaults.max_replans),
        max_reroutes=_num(env, "MAX_REROUTES", int, defaults.max_reroutes),
        max_revisions=_num(env, "MAX_REVISIONS", int, defaults.max_revisions),
        max_escalations=_num(env, "MAX_ESCALATIONS", int, defaults.max_escalations),
        confidence_threshold=_threshold(env, defaults.confidence_threshold),
    )
    by_role = {}
    for role in TOLERANCE_ROLES:
        value = _fraction(env, f"SOFT_REFUSAL_TOLERANCE_{role.upper()}", None)
        if value is not None:
            by_role[role] = value
    phoenix_url = (env.get("PHOENIX_URL") or "").strip() or None
    if phoenix_url:
        from app.telemetry import require_local

        phoenix_url = require_local(phoenix_url)  # ConfigError unless it is this machine
    if deploy not in ("local", "remote"):
        raise ConfigError(f"--deploy: unknown value {deploy!r} (local or remote)")
    auth_mode = (env.get("AUTH_MODE") or "").strip().lower() or None
    if auth_mode is not None and auth_mode not in ("password", "oidc"):
        raise ConfigError(f"AUTH_MODE is password or oidc, got {auth_mode!r}")
    if auth_mode is not None and deploy != "remote":
        # Never ignored silently: local mode has one user and the one-time start link.
        raise ConfigError("AUTH_MODE applies to --deploy remote; local mode signs in with the start link")
    settings = Settings(
        deploy=deploy,
        auth_mode=auth_mode,
        public_url=(env.get("PUBLIC_URL") or "").strip().rstrip("/") or None,
        oidc_issuer=(env.get("OIDC_ISSUER") or "").strip().rstrip("/") or None,
        oidc_client_id=(env.get("OIDC_CLIENT_ID") or "").strip() or None,
        oidc_client_secret=(env.get("OIDC_CLIENT_SECRET") or "").strip() or None,
        phoenix_url=phoenix_url,
        data_dir=Path((env.get("DATA_DIR") or "./data").strip()).resolve(),
        endpoint=endpoint,
        limits=limits,
        safety=safety,
        content_policy=content_policy,
        user_id=user_id,
        sandbox_image=(env.get("SANDBOX_IMAGE") or "").strip() or "agent-sandbox:latest",
        shell_timeout=_num(env, "SHELL_TIMEOUT", float, 120.0),
        test_command=(env.get("TEST_COMMAND") or "").strip() or None,
        metacognition=metacognition,
        ladder=() if mix else _local_ladder(load_ladder(env), local_only),
        judge=load_judge(env),
        mix=mix,
        mixes_file=mixes_file,
        db_backend=database[0],
        postgres_uri=database[1],
        local_only=local_only,
        require_zdr=require_zdr,
        role_models=role_models,
        rate_limit_retries=_num(env, "RATE_LIMIT_RETRIES", int, 2),
        rate_limit_backoff=_num(env, "RATE_LIMIT_BACKOFF", float, 1.0),
        env=dict(env),
        soft_tolerance=_fraction(env, "SOFT_REFUSAL_TOLERANCE", 0.5),
        soft_tolerance_by_role=by_role,
        web=load_web(env),
        no_web=no_web,
        embed=load_embed(env, endpoint),
        **{name: Path(env[key].strip()).resolve()
           for name, key in (("references_dir", "REFERENCES_DIR"), ("styles_file", "STYLES_FILE"),
                             ("policy_file", "POLICY_FILE"), ("mcp_file", "MCP_FILE"),
                             ("users_file", "USERS_FILE"))
           if (env.get(key) or "").strip()},
    )
    if deploy == "remote":
        from app.auth import check_remote

        check_remote(settings)  # ConfigError naming what is missing
    return settings
