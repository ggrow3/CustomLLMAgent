"""Helpers for the Phase 10 tests: the server on a mix, called as the browser calls it."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import yaml
from playwright.async_api import expect

from app.mixes import LOCAL_FILE
from tests.phase09.support import mix_harness
from tests.ui.kit import UI, browser_page, serving

PAID_SECRET = "sk-paid-0123456789-secret"


class Api:
    """A signed-in HTTP client: the session cookie and the CSRF header, as the page sends them."""

    def __init__(self, h: Any, served: Any, port: int, client: httpx.AsyncClient) -> None:
        self.h, self.served, self.port, self.client = h, served, port, client
        self.manager = served.manager
        self.csrf = ""

    async def call(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        headers = {"x-csrf-token": self.csrf, "origin": f"http://127.0.0.1:{self.port}"} if method != "GET" else {}
        response = await self.client.request(method, path, json=body, headers=headers)
        self.last_text = response.text
        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, response.text

    async def get(self, path: str) -> Any:
        status, body = await self.call("GET", path)
        assert status == 200, (status, body)
        return body

    async def put(self, path: str, body: Any = None) -> tuple[int, Any]:
        return await self.call("PUT", path, body if body is not None else {})

    async def post(self, path: str, body: Any = None) -> tuple[int, Any]:
        return await self.call("POST", path, body if body is not None else {})

    async def delete(self, path: str) -> tuple[int, Any]:
        return await self.call("DELETE", path)

    async def wait_status(self, thread_id: str, *statuses: str, timeout: float = 20) -> dict[str, Any]:
        return await UI.wait_status(self, thread_id, *statuses, timeout=timeout)  # type: ignore[arg-type]


@asynccontextmanager
async def api(settings: Any, models: dict[str, Any], **runtime_kwargs: Any):
    async with mix_harness(settings, models, **runtime_kwargs) as h:
        async with serving(h) as (served, port):
            base = f"http://127.0.0.1:{port}"
            async with httpx.AsyncClient(base_url=base, timeout=30) as client:
                signed = await client.get(served.security.start_url().replace(base, ""))
                assert signed.status_code == 303, signed.text
                view = Api(h, served, port, client)
                view.csrf = (await client.get("/api/session")).json()["csrf"]
                yield view


@asynccontextmanager
async def mix_ui(settings: Any, models: dict[str, Any], **runtime_kwargs: Any):
    """The server on a mix, with a signed-in browser."""
    async with mix_harness(settings, models, **runtime_kwargs) as h:
        async with serving(h) as (served, port), browser_page() as (page, context):
            view = UI(h, served, port, page, context)
            view.server_task = served.task
            page.on("pageerror", lambda exc: view.errors.append(str(exc)))
            await page.goto(served.security.start_url())
            await expect(page.get_by_test_id("status-bar")).to_be_visible()
            try:
                yield view
            finally:
                served.task = view.server_task
            assert not view.errors, f"the page raised errors: {view.errors}"


def local_file(path: Path) -> Path:
    return path.with_name(LOCAL_FILE)


def read_local(path: Path) -> dict[str, Any]:
    target = local_file(path)
    return yaml.safe_load(target.read_text(encoding="utf-8")) if target.is_file() else {}


def audit_rows(settings: Any) -> list[dict[str, Any]]:
    import json

    target = settings.data_dir / "model_audit.jsonl"
    if not target.is_file():
        return []
    return [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
