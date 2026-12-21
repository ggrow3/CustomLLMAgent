"""Helpers for the Phase 9 tests: a mixes.yaml of the test's own, scripted models by name."""

from __future__ import annotations

import io
import json
import threading
from contextlib import asynccontextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml

from app import refusal
from app.config import Settings, load_settings
from app.main import open_runtime
from tests.conftest import FakeOpenAI, Harness

LOCAL_URL = "http://127.0.0.1:9/v1"
CLOUD_URL = "https://api.example/v1"


def local(model: str, **over: Any) -> dict[str, Any]:
    """A free model on this machine."""
    return {"base_url": LOCAL_URL, "model": model, "context_window": 100_000, "supports_tools": True,
            "price_in": 0, "price_out": 0, "zdr": True, **over}


def cloud(model: str, **over: Any) -> dict[str, Any]:
    """A paid model on another host."""
    return {"base_url": CLOUD_URL, "model": model, "context_window": 100_000, "supports_tools": True,
            "price_in": 3.0, "price_out": 15.0, "zdr": True, "api_key_env": "PAID_KEY", **over}


def write_mixes(tmp_path: Path, models: dict[str, Any], mixes: dict[str, Any]) -> Path:
    path = tmp_path / "config" / "mixes.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"models": models, "mixes": mixes}, sort_keys=False), encoding="utf-8")
    return path


def one_mix(roles: dict[str, str], *, hosts: list[str] | None = None, **more: Any) -> dict[str, Any]:
    return {"hosts": hosts or ["127.0.0.1", "localhost"], "roles": roles, **more}


def same(model: str) -> dict[str, str]:
    return {"planner": model, "executor": model, "writer": model}


def env_for(tmp_path: Path, path: Path, mix: str | None, **env: str) -> dict[str, str]:
    base = {"DATA_DIR": str(tmp_path / "data"), "MIXES_FILE": str(path), **env}
    if mix:
        base["AGENT_MIX"] = mix
    return base


def mix_settings(tmp_path: Path, path: Path, mix: str, *, safety: str = "sandboxed",
                 metacognition: str = "light", require_zdr: bool = False, **env: str) -> Settings:
    return load_settings(env_for(tmp_path, path, mix, **env), safety=safety, metacognition=metacognition,
                         require_zdr=require_zdr)


@asynccontextmanager
async def mix_harness(settings: Settings, models: dict[str, Any], **runtime_kwargs: Any):
    """A run on a mix, with a scripted model per model name. A name with no
    script is built by the factory, as in a real run."""
    lines: list[str] = []

    async def no_wait(seconds: float) -> None:
        waits.append(seconds)

    waits: list[float] = []
    runtime_kwargs.setdefault("sleep", no_wait)
    async with open_runtime(settings, models=models, printer=lines.append, **runtime_kwargs) as (rt, graph):
        h = Harness(settings, rt, graph, lines)
        h.waits = waits  # type: ignore[attr-defined]
        yield h


def of(events: list[Any], kind: str) -> list[dict[str, Any]]:
    return [e.data for e in events if e.type == kind]


def calls_by_role(events: list[Any]) -> list[tuple[str, str]]:
    return [(e.data["role"], e.data["model"]) for e in events if e.type == "model_call"]


def qualification(host: str, model: str, refusals: int, n: int, tools: tuple[int, int] = (0, 0),
                  filtering: str = "unknown") -> dict[str, Any]:
    """A stored qualification result, in the shape evals/qualify.py writes."""
    return {"key": f"{host}|{model}", "model": model, "host": host, "ts": 1.0, "prompts": n, "answered": n,
            "hard": refusal.rate(refusals, n), "soft": refusal.rate(0, n),
            "tool_calls": refusal.rate(*tools), "hosted_filtering": filtering, "enough": n >= 30}


def write_qualifications(data_dir: Path, rows: list[dict[str, Any]]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qualifications.json").write_text(json.dumps({row["key"]: row for row in rows}), encoding="utf-8")


class TrackingEnv(dict):
    """An environment that records which names were read."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.read: list[str] = []

    def get(self, key, default=None):  # type: ignore[override]
        self.read.append(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self.read.append(key)
        return super().__getitem__(key)


class RateLimited(FakeOpenAI):
    """The fake endpoint, answering 429 for the models in `limited`."""

    limited: set[str] = set()
    hits: list[str] = []

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        model = json.loads(raw)["model"]
        if model in type(self).limited:
            type(self).hits.append(model)
            self._send(429, {"error": {"message": "rate limit reached", "type": "rate_limit_error"}})
            return
        self.rfile = io.BytesIO(raw)
        super().do_POST()


@asynccontextmanager
async def limited_server(limited: set[str]):
    RateLimited.requests, RateLimited.hits, RateLimited.limited = [], [], set(limited)
    RateLimited.delay = 0.0
    server = ThreadingHTTPServer(("127.0.0.1", 0), RateLimited)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()
