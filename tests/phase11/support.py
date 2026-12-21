"""Helpers for the Phase 11 tests.

- A fresh Postgres database per test, in the server of docker-compose.yml.
- A recorded LiteLLM proxy: chat completions with the `x-litellm-*` response
  headers the proxy sends, served by an httpx mock transport.
- An mcp.json of the test's own, naming the stdio server in this directory.
"""

from __future__ import annotations

import json
import os
import re
import sys
import uuid
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator

import httpx2 as httpx
import psycopg

from app.config import Settings
from tests.phase09.support import cloud, local, one_mix, same, write_mixes

PG_URI = os.environ.get("TEST_POSTGRES_URI") or "postgresql://agent:agent@127.0.0.1:5433/agent"
PROXY_URL = "http://127.0.0.1:4000/v1"
CLOUD_HOST = "api.example"
MCP_SERVER = Path(__file__).with_name("mcp_server.py")


# --- Postgres -----------------------------------------------------------------


@contextmanager
def fresh_database() -> Iterator[str]:
    """A new, empty database. It is dropped when the test is over."""
    name = "t_" + uuid.uuid4().hex[:16]
    with psycopg.connect(PG_URI, autocommit=True, connect_timeout=5) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    try:
        yield re.sub(r"/[^/?]+(\?|$)", f"/{name}\\1", PG_URI, count=1)
    finally:
        with psycopg.connect(PG_URI, autocommit=True, connect_timeout=5) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def pg_count(uri: str, table: str, where: str = "TRUE", params: tuple = ()) -> int:
    """Rows of a table, over every data directory's schema in the database."""
    with psycopg.connect(uri, connect_timeout=5) as conn:
        schemas = [s for (s,) in conn.execute(
            "SELECT table_schema FROM information_schema.tables WHERE table_name = %s", (table,))]
        return sum(conn.execute(f'SELECT count(*) FROM "{s}".{table} WHERE {where}', params).fetchone()[0]
                   for s in schemas)


# --- the failover proxy -------------------------------------------------------


def failover_models(**proxy: Any) -> dict[str, Any]:
    """A local model, a paid cloud model, and the proxy that answers from one of them."""
    return {
        "local-main": local("local-a"),
        "cloud-paid": cloud("cloud-b"),  # $3 in, $15 out per million tokens
        "failover": {"base_url": PROXY_URL, "model": "failover", "context_window": 100_000,
                     "supports_tools": True, "backends": ["local-main", "cloud-paid"], **proxy},
    }


def failover_file(tmp_path: Path, **proxy: Any) -> Path:
    return write_mixes(tmp_path, failover_models(**proxy), {
        "hybrid_failover": one_mix(same("failover"), hosts=["127.0.0.1", "localhost", CLOUD_HOST]),
        "free_local": one_mix(same("local-main")),
    })


class Proxy:
    """A recorded LiteLLM proxy.

    `answers` names the backend that answers each request, in order (the last
    one repeats). An entry is a `model_info.id`, or None for a reply that
    does not say who answered. The agent's side is the Phase 1 coding task:
    the planner gets a one-step plan, the executor writes greeting.txt and
    then reports.
    """

    USAGE = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200}

    def __init__(self, *answers: str | None, api_bases: dict[str, str] | None = None,
                 send_id: bool = True) -> None:
        self.answers = list(answers) or ["local-main"]
        self.api_bases = api_bases or {"local-main": "http://127.0.0.1:9/v1", "cloud-paid": "https://api.example/v1"}
        self.send_id = send_id
        self.requests: list[dict[str, Any]] = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"status": "alive"})
        body = json.loads(request.content)
        index = len(self.requests)
        self.requests.append({"url": str(request.url), "auth": request.headers.get("authorization"), "body": body})
        backend = self.answers[min(index, len(self.answers) - 1)]
        headers: dict[str, str] = {"x-litellm-model-group": "failover"}
        if backend is not None:
            if self.send_id:
                headers["x-litellm-model-id"] = backend
            headers["x-litellm-model-api-base"] = self.api_bases[backend]
            headers["x-litellm-attempted-fallbacks"] = "1" if backend != "local-main" else "0"
        tools = [t["function"]["name"] for t in body.get("tools", [])]
        has_result = any(m["role"] == "tool" for m in body["messages"])
        call_args, content = None, None
        if "write_file" not in tools:
            content = "1. write the greeting"
        elif not has_result:
            call_args = ("write_file", {"path": "greeting.txt", "content": "hi from the proxy\n"})
        else:
            content = "wrote greeting.txt"
        # LiteLLM answers with the alias that was asked for, not the deployment.
        base = {"id": f"chatcmpl-{index}", "created": 1, "model": body["model"]}
        finish = "tool_calls" if call_args else "stop"
        tool_calls = [{"index": 0, "id": f"call_{index}", "type": "function", "function": {
            "name": call_args[0], "arguments": json.dumps(call_args[1])}}] if call_args else None
        if not body.get("stream"):
            message: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                message["tool_calls"] = [{k: v for k, v in tool_calls[0].items() if k != "index"}]
            return httpx.Response(200, headers=headers, json={
                **base, "object": "chat.completion", "usage": self.USAGE,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}]})
        if tool_calls:
            deltas: list[dict[str, Any]] = [{"role": "assistant", "tool_calls": tool_calls}]
        else:
            words = re.findall(r"\S+\s*", content or "")
            deltas = [{"role": "assistant", "content": words[0]}] + [{"content": w} for w in words[1:]]
        chunks: list[dict[str, Any]] = [
            {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
            for d in deltas]
        chunks.append({**base, "object": "chat.completion.chunk",
                       "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        chunks.append({**base, "object": "chat.completion.chunk", "choices": [], "usage": self.USAGE})
        payload = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={**headers, "content-type": "text/event-stream"}, content=payload.encode())


# Tokens of one recorded reply, priced at the cloud backend's rates ($3 / $15 per million).
CLOUD_CALL_USD = 1000 * 3.0 / 1e6 + 200 * 15.0 / 1e6


# --- MCP ----------------------------------------------------------------------


def notes_server(log: Path, modes: list[str], tools: dict[str, str] | None = None) -> dict[str, Any]:
    """The test server's entry in mcp.json. It offers lookup, add_note and purge."""
    entry: dict[str, Any] = {"command": sys.executable, "args": [str(MCP_SERVER), str(log)], "modes": modes}
    if tools is not None:
        entry["tools"] = tools
    return entry


def write_mcp(tmp_path: Path, servers: dict[str, Any]) -> Path:
    path = tmp_path / "config" / "mcp.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mcpServers": servers}, indent=2), encoding="utf-8")
    return path


def with_mcp(settings: Settings, path: Path) -> Settings:
    return replace(settings, mcp_file=path)


def server_calls(log: Path) -> list[dict[str, Any]]:
    """The calls that reached the MCP server."""
    if not log.is_file():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
