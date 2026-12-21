"""A running UI for tests: the real server, a real browser, a scripted model."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from playwright.async_api import Page, async_playwright, expect

from app.server import build_server, free_port
from tests.conftest import Harness, Script, harness, make_settings

SHOTS = Path(__file__).parent / "screenshots"
VIEWPORT = {"width": 1440, "height": 900}
expect.set_options(timeout=10_000)


async def all_ok() -> list[dict[str, Any]]:
    return [
        {"id": "endpoint", "name": "Model endpoint", "ok": True, "detail": "localhost is reachable", "fix": ""},
        {"id": "api_key", "name": "API key", "ok": True, "detail": "not needed for a local endpoint", "fix": ""},
        {"id": "docker", "name": "Docker", "ok": True, "detail": "running", "fix": ""},
        {"id": "sandbox_image", "name": "Sandbox image", "ok": True, "detail": "agent-sandbox:latest is built", "fix": ""},
    ]


class UI:
    def __init__(self, h: Harness, served: Any, port: int, page: Page, context: Any) -> None:
        self.h, self.served, self.port, self.page, self.context = h, served, port, page, context
        self.base = f"http://127.0.0.1:{port}"
        self.manager = served.manager
        self.security = served.security
        self.errors: list[str] = []

    async def start_run(self, task: str = "write the file", safety: str | None = None) -> str:
        """Start a run through the API, as the form does."""
        result = await self.post("/api/threads", {"task": task, "safety": safety or self.h.settings.safety})
        assert result["status"] == 200, result
        return result["body"]["thread_id"]

    async def post(self, path: str, body: Any, method: str = "POST") -> dict[str, Any]:
        """A same-origin request from the page, with the session's CSRF token."""
        return await self.page.evaluate(
            """async ([path, body, method]) => {
                const session = await (await fetch('/api/session')).json()
                const r = await fetch(path, {method, body: JSON.stringify(body),
                    headers: {'X-CSRF-Token': session.csrf, 'Content-Type': 'application/json'}})
                return {status: r.status, body: await r.json().catch(() => ({}))}
            }""",
            [path, body, method],
        )

    async def open_thread(self, thread_id: str) -> None:
        await self.page.goto(f"{self.base}/threads/{thread_id}")
        await expect(self.page.get_by_test_id("thread-task")).to_be_visible()

    async def wait_status(self, thread_id: str, *statuses: str, timeout: float = 20) -> dict[str, Any]:
        """Wait, on the server side, until the thread reports one of the statuses and is idle."""
        from app.runs import effective_status

        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            snapshot = await self.h.state(thread_id)
            info = await self.h.runtime.threads.get(thread_id)
            status = effective_status(snapshot.values, info.control if info else None) if snapshot.values else None
            waiting = thread_id in self.manager._waiting
            if thread_id in self.manager.errors:
                status = "failed"
            if status in statuses and (waiting or not self.manager.active(thread_id)):
                return dict(snapshot.values) | {"status": status}
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError(f"thread {thread_id} is {status!r}, wanted {statuses}; "
                                     f"error={self.manager.errors.get(thread_id)}")
            await asyncio.sleep(0.05)

    async def stop_server(self) -> None:
        """The server goes away; the runs in this process keep going."""
        self.served.server.should_exit = True
        self.served.app.state.closing.set()
        await asyncio.gather(self.server_task, return_exceptions=True)

    async def start_server(self) -> None:
        """A server for the same application comes back on the same port."""
        from app.server import make_uvicorn

        self.served.app.state.closing.clear()
        self.served.server = make_uvicorn(self.served.app, "127.0.0.1", self.port)
        self.server_task = asyncio.create_task(self.served.server.serve())
        while not self.served.server.started:
            await asyncio.sleep(0.02)

    async def shot(self, phase: str, name: str) -> Path:
        target = SHOTS / phase / f"{name}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        await self.page.screenshot(path=str(target))
        return target


@asynccontextmanager
async def serving(h: Harness, **app_kwargs: Any):
    """Run the server for an open harness, on a free port, in this event loop."""
    port = app_kwargs.pop("port", None) or free_port()
    app_kwargs.setdefault("health", all_ok)
    app_kwargs.setdefault("rebuild_model", False)
    served = build_server(h.runtime, h.graph, port=port, **app_kwargs)
    served.task = asyncio.create_task(served.server.serve())  # type: ignore[attr-defined]
    while not served.server.started:
        await asyncio.sleep(0.02)
    try:
        yield served, port
    finally:
        served.app.state.closing.set()
        served.server.should_exit = True
        await asyncio.gather(served.task, return_exceptions=True)  # type: ignore[attr-defined]
        await served.manager.close()
        if served.keys is not None:
            await served.keys.close()


@asynccontextmanager
async def browser_page(color_scheme: str = "light"):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        context = await browser.new_context(viewport=VIEWPORT, color_scheme=color_scheme)  # type: ignore[arg-type]
        try:
            yield await context.new_page(), context
        finally:
            await browser.close()


@asynccontextmanager
async def ui(tmp_path: Path, script: Script | None = None, *, safety: str = "sandboxed", sign_in: bool = True,
             runtime_kwargs: dict[str, Any] | None = None, settings: Any = None, **app_kwargs: Any):
    """The whole thing: harness, server, browser, signed in."""
    limits = app_kwargs.pop("limits", {})
    settings = settings or make_settings(tmp_path, safety=safety, **limits)
    async with harness(settings, script or Script(), **(runtime_kwargs or {})) as h:
        async with serving(h, **app_kwargs) as (served, port), browser_page() as (page, context):
            view = UI(h, served, port, page, context)
            view.server_task = served.task
            page.on("pageerror", lambda exc: view.errors.append(str(exc)))
            if sign_in:
                await page.goto(served.security.start_url())
                await expect(page.get_by_test_id("status-bar")).to_be_visible()
            try:
                yield view
            finally:
                served.task = view.server_task  # the one that is running now
            assert not view.errors, f"the page raised errors: {view.errors}"
