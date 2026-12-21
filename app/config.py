"""Settings, loaded from the environment (and `.env`)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

CURRENT_PHASE = 5


class ConfigError(Exception):
    """A setting is missing, malformed or not available yet."""


class NotAvailableYet(ConfigError):
    """A flag or env var belongs to a later phase."""

    def __init__(self, name: str) -> None:
        super().__init__(f"{name}: not available yet")
        self.name = name


# Env vars introduced by later phases. Setting one now is an error, so a
# setting can never be silently ignored.
_LATER_ENV = (
    "POSTGRES_URI",
    "AGENT_MIX",
    "PLANNER_MODEL",
    "EXECUTOR_MODEL",
    "WRITER_MODEL",
    "EMBED_BASE_URL",
    "EMBED_MODEL",
    "MAX_ESCALATIONS",
    "MAX_REROUTES",
    "LOCAL_ONLY",
    "AUTH_MODE",
    "ABLITERATE_CMD",
)

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_local_host(host: str | None) -> bool:
    return (host or "").lower() in _LOCAL_HOSTS


@dataclass(frozen=True)
class Endpoint:
    """One model endpoint (`models-and-content.md` M2, single-endpoint part)."""

    base_url: str
    model: str
    api_key: str | None
    context_window: int
    price_in: float | None = None  # USD per million input tokens
    price_out: float | None = None  # USD per million output tokens

    @property
    def host(self) -> str:
        host = urlparse(self.base_url).hostname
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
    for name in env:
        if name.startswith("LADDER_") and (env.get(name) or "").strip():
            raise NotAvailableYet(name)
    if (env.get("DB_BACKEND") or "sqlite").strip().lower() != "sqlite":
        raise NotAvailableYet("DB_BACKEND=" + env["DB_BACKEND"].strip())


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


def load_settings(
    env: dict[str, str] | None = None,
    *,
    safety: str = "safe",
    content_policy: str = "open",
    user_id: str = "local",
    dotenv: bool = True,
    metacognition: str = "light",
) -> Settings:
    if env is None:
        if dotenv:
            load_dotenv()
        env = dict(os.environ)
    check_env_available(env)
    env = dict(env)
    data_dir = Path((env.get("DATA_DIR") or "./data").strip()).resolve()
    for key, value in read_overrides(data_dir).items():
        env[OVERRIDE_KEYS[key]] = "" if value is None else str(value)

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
    defaults = Limits()
    limits = Limits(
        max_steps=_num(env, "MAX_STEPS", int, defaults.max_steps),
        max_tool_retries=_num(env, "MAX_TOOL_RETRIES", int, defaults.max_tool_retries),
        max_cost_usd=_num(env, "MAX_COST_USD", float),
        max_output_tokens=_num(env, "MAX_OUTPUT_TOKENS", int, defaults.max_output_tokens),
        tool_output_limit=_num(env, "TOOL_OUTPUT_LIMIT", int, defaults.tool_output_limit),
        max_replans=_num(env, "MAX_REPLANS", int, defaults.max_replans),
    )
    return Settings(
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
    )
