"""The local web server: static UI, event stream, action endpoints.

The UI is one more consumer of the event stream and one more caller of the
resume path (`ui.md` U3). Nothing here approves or runs anything by a second
route, and nothing here can loosen a guard.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Awaitable, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse

from app.config import Endpoint, is_local_host, read_overrides, write_overrides
from app.events import Event, format_cost
from app.graphs.coding import Runtime
from app.llm_factory import build_endpoint_model
from app.runs import LimitRaised, RunManager, UsageError, effective_status, pending_calls, thread_config, tighten_limits
from app.safety import TIERS
from app.server import health as health_checks
from app.server.security import COOKIE, Security
from app.workspace import validate_id

UI_DIST = Path(__file__).resolve().parent.parent.parent / "ui" / "dist"
HealthFn = Callable[[], Awaitable[list[dict[str, Any]]]]

# What the new-run form offers, and the phase that adds what is not there yet.
FORM_OPTIONS = {
    "modes": [
        {"value": "coding", "label": "Coding", "phase": None},
        {"value": "research", "label": "Research", "phase": 7},
        {"value": "writing", "label": "Writing", "phase": 8},
    ],
    "content_policies": [
        {"value": "open", "label": "Open", "phase": None},
        {"value": "custom", "label": "Custom", "phase": 6},
    ],
    "later": [
        {"name": "Metacognition", "phase": 5},
        {"name": "Style", "phase": 8},
        {"name": "Source thread", "phase": 8},
        {"name": "Mix", "phase": 9},
    ],
}


def _event_json(event: Event) -> dict[str, Any]:
    return {"id": event.id, "type": event.type, "ts": event.ts, "data": event.data}


def _sse(event: Event) -> str:
    head = f"id: {event.id}\n" if event.id else ""
    return f"{head}event: {event.type}\ndata: {json.dumps(event.data)}\n\n"


def create_app(
    runtime: Runtime,
    graph: Any,
    manager: RunManager,
    security: Security,
    *,
    health: HealthFn | None = None,
    ui_dist: Path = UI_DIST,
    rebuild_model: bool = True,
) -> FastAPI:
    app = FastAPI(title="Custom LLM Agent", docs_url=None, redoc_url=None, openapi_url=None)
    ceiling = runtime.settings.safety  # the loosest tier this process was started with
    app.state.closing = asyncio.Event()  # set when the server is shutting down

    async def get_health() -> list[dict[str, Any]]:
        return await (health() if health else health_checks.run_checks(runtime.settings))

    @app.middleware("http")
    async def guard(request: Request, call_next):
        refusal = security.check(request)
        if refusal is not None:
            return refusal
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; font-src 'self' data:; connect-src 'self'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        return response

    def fail(status: int, message: str, **extra: Any) -> HTTPException:
        return HTTPException(status, detail={"error": message, **extra})

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {"error": str(exc.detail)}
        return JSONResponse(detail, status_code=exc.status_code)

    # --- session -----------------------------------------------------------

    @app.get("/auth")
    async def auth(token: str = ""):
        session = security.exchange(token)
        if session is None:
            return JSONResponse(
                {"error": "this start link has already been used or is not valid; "
                          "restart the server for a new one", "guard": "token"},
                status_code=403,
            )
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(COOKIE, session, httponly=True, samesite="strict", path="/", max_age=30 * 86400)
        return response

    @app.get("/api/session")
    async def session(request: Request):
        return {"csrf": security.sessions[security.session_of(request)], "user": runtime.settings.user_id}

    # --- threads -----------------------------------------------------------

    async def summary(info: Any) -> dict[str, Any]:
        snapshot = await graph.aget_state(thread_config(info.thread_id))
        values = snapshot.values
        active = manager.active(info.thread_id)
        status = effective_status(values, info.control, active) if values else "starting"
        if info.thread_id in manager.errors:
            status = "failed"
        spent = await runtime.threads.spent(info.thread_id)
        return {
            "thread_id": info.thread_id,
            "task": info.task or values.get("task"),
            "mode": info.mode,
            "status": status,
            "active": active,
            "needs_you": status == "awaiting_approval",
            "cost": spent,
            "cost_text": format_cost(spent),
            "created": info.created,
            "_snapshot": snapshot,
        }

    async def find(thread_id: str) -> Any:
        try:
            validate_id(thread_id, "thread id")
        except ValueError as exc:
            raise fail(404, str(exc)) from exc
        info = await runtime.threads.get(thread_id)
        if info is None or info.user_id != runtime.settings.user_id:
            raise fail(404, f"no thread {thread_id!r}")
        return info

    @app.get("/api/threads")
    async def threads():
        rows = [await summary(info) for info in await runtime.threads.all(runtime.settings.user_id)]
        for row in rows:
            row.pop("_snapshot")
        return {"threads": sorted(rows, key=lambda r: -r["created"])}

    @app.get("/api/threads/{thread_id}")
    async def thread(thread_id: str):
        info = await find(thread_id)
        row = await summary(info)
        snapshot = row.pop("_snapshot")
        values = snapshot.values
        runtime.load_thread(info) if thread_id not in runtime.thread_safety else None
        limits = runtime.limits_for(thread_id)
        calls = pending_calls(snapshot)
        endpoint = runtime.settings.endpoint
        return {
            **row,
            "safety": info.safety,
            "content_policy": info.content_policy,
            "tainted": bool(values.get("tainted_by_untrusted")),
            "taint_sources": values.get("taint_sources") or [],
            "model": endpoint.model,
            "host": endpoint.host,
            "next": list(snapshot.next),
            "pending": [c for c in (calls or []) if c.get("needs_approval", True)],
            "parked_at_gate": bool(values.get("pending_call")) and not manager.active(thread_id),
            "limits": {"max_steps": limits.max_steps, "max_tool_retries": limits.max_tool_retries,
                       "max_cost_usd": limits.max_cost_usd},
            "steps": values.get("step_count", 0),
            "result": values.get("result"),
            "error": manager.errors.get(thread_id),
        }

    @app.post("/api/threads")
    async def start(request: Request):
        body = await request.json()
        task = str(body.get("task") or "").strip()
        mode = body.get("mode", "coding")
        safety = body.get("safety", "safe")
        policy = body.get("content_policy", "open")
        if not task:
            raise fail(400, "a prompt is required")
        if mode != "coding":
            raise fail(400, f"mode {mode!r}: not available yet")
        if policy != "open":
            raise fail(400, f"content policy {policy!r}: not available yet")
        if safety not in TIERS:
            raise fail(400, f"unknown safety tier {safety!r}")
        if TIERS.index(safety) > TIERS.index(ceiling):
            raise fail(403, f"this server was started with --safety {ceiling}; a looser tier "
                            "needs the command line", guard="safety")
        if safety == "autonomous" and body.get("confirm") != "autonomous":
            raise fail(400, "type 'autonomous' to confirm that nothing will be asked", guard="safety")
        failing = health_checks.blocking(await get_health(), mode)
        if failing:
            names = ", ".join(row["name"] for row in failing)
            raise fail(409, f"cannot start: {names} failing", failing=failing)
        thread_id = uuid.uuid4().hex[:12]
        try:
            await manager.start(thread_id, task, safety=safety, content_policy=policy)
        except UsageError as exc:
            raise fail(400, str(exc)) from exc
        return {"thread_id": thread_id}

    @app.get("/api/threads/{thread_id}/events")
    async def events(thread_id: str, after: int = 0):
        await find(thread_id)
        return {"events": [_event_json(e) for e in await runtime.bus.history(thread_id, after)]}

    @app.get("/api/threads/{thread_id}/stream")
    async def stream(thread_id: str, request: Request, after: int = 0):
        """Server-sent events: stored events after the last one seen, then live."""
        await find(thread_id)
        last = request.headers.get("last-event-id")
        start_after = int(last) if last and last.isdigit() else after
        queue: asyncio.Queue[Event] = asyncio.Queue()

        def receive(event: Event) -> None:
            if event.thread_id == thread_id:
                queue.put_nowait(event)

        async def body():
            # Subscribe first, then replay, so nothing falls between the two.
            runtime.bus.subscribe(receive, transient=True)
            try:
                sent = start_after
                for event in await runtime.bus.history(thread_id, start_after):
                    sent = event.id
                    yield _sse(event)
                yield ": ready\n\n"
                closing: asyncio.Event = app.state.closing
                while not closing.is_set():
                    get = asyncio.ensure_future(queue.get())
                    stop = asyncio.ensure_future(closing.wait())
                    try:
                        done, _ = await asyncio.wait({get, stop}, timeout=15, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        stop.cancel()
                        if not get.done():
                            get.cancel()
                    if get not in done:
                        if not done:
                            yield ": keep-alive\n\n"
                        continue
                    event = get.result()
                    if event.id:
                        if event.id <= sent:
                            continue  # already replayed
                        sent = event.id
                    yield _sse(event)
            finally:
                runtime.bus.unsubscribe(receive)

        return StreamingResponse(body(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    # --- actions (all go through the run manager) --------------------------

    def act(fn):
        async def wrapped(*args, **kwargs):
            try:
                return await fn(*args, **kwargs)
            except LimitRaised as exc:
                raise fail(403, str(exc), guard="limits") from exc
            except (UsageError, ValueError) as exc:
                raise fail(409 if isinstance(exc, UsageError) else 400, str(exc)) from exc
        return wrapped

    @app.post("/api/threads/{thread_id}/stop")
    async def stop(thread_id: str):
        await find(thread_id)
        await act(manager.stop)(thread_id)
        return {"ok": True}

    @app.post("/api/threads/{thread_id}/pause")
    async def pause(thread_id: str):
        await find(thread_id)
        try:
            manager.pause(thread_id)
        except UsageError as exc:
            raise fail(409, str(exc)) from exc
        return {"ok": True}

    @app.post("/api/threads/{thread_id}/resume")
    async def resume(thread_id: str):
        await find(thread_id)
        await act(manager.resume)(thread_id)
        return {"ok": True}

    @app.post("/api/threads/{thread_id}/approve")
    async def approve(thread_id: str, request: Request):
        await find(thread_id)
        body = await request.json()
        await act(manager.approve)(thread_id, body.get("decisions"))
        return {"ok": True}

    @app.post("/api/threads/{thread_id}/limits")
    async def limits(thread_id: str, request: Request):
        info = await find(thread_id)
        if thread_id not in runtime.limit_overrides:
            runtime.load_thread(info)
        accepted = await act(tighten_limits)(runtime, thread_id, await request.json())
        return {"ok": True, "accepted": accepted}

    # --- graph, health, settings -------------------------------------------

    @app.get("/api/graph")
    async def graph_view():
        drawn = graph.get_graph()
        nodes = [name for name in drawn.nodes if not name.startswith("__")]
        # LangGraph wraps the start and end labels in <p>; they are plain text here.
        source = drawn.draw_mermaid().replace("<p>", "").replace("</p>", "")
        return {"mermaid": source, "nodes": nodes}

    @app.get("/api/options")
    async def options():
        tiers = [{"value": t, "label": t, "allowed": TIERS.index(t) <= TIERS.index(ceiling)} for t in TIERS]
        return {**FORM_OPTIONS, "safety": tiers, "ceiling": ceiling}

    @app.get("/api/health")
    async def health_view():
        rows = await get_health()
        return {"rows": rows, "blocking": {"coding": [r["id"] for r in health_checks.blocking(rows)]}}

    def endpoint_view() -> dict[str, Any]:
        endpoint = runtime.settings.endpoint
        return {
            "base_url": endpoint.base_url,
            "model": endpoint.model,
            "context_window": endpoint.context_window,
            "price_in": endpoint.price_in,
            "price_out": endpoint.price_out,
            "is_local": endpoint.is_local,
            # Only whether a key exists. Its value never leaves the server.
            "key_present": bool(endpoint.api_key),
            "overridden": sorted(read_overrides(runtime.settings.data_dir)),
        }

    @app.get("/api/settings")
    async def settings_view():
        return endpoint_view()

    @app.put("/api/settings")
    async def settings_update(request: Request):
        body = await request.json()
        current = runtime.settings.endpoint
        try:
            base_url = str(body.get("base_url", current.base_url)).strip()
            model = str(body.get("model", current.model)).strip()
            window = int(body.get("context_window", current.context_window))
            prices = {}
            for name in ("price_in", "price_out"):
                raw = body.get(name, getattr(current, name))
                prices[name] = None if raw in (None, "") else float(raw)
        except (TypeError, ValueError) as exc:
            raise fail(400, f"not a valid value: {exc}") from exc
        if not base_url or not model or window <= 0 or any(p is not None and p < 0 for p in prices.values()):
            raise fail(400, "base URL, model and a positive context window are required; prices cannot be negative")
        candidate = Endpoint(base_url, model, current.api_key, window, **prices)
        try:
            host = candidate.host
        except Exception as exc:  # noqa: BLE001
            raise fail(400, str(exc)) from exc
        if host != current.host and not is_local_host(host):
            # Pointing the agent at a new remote host can send data and spend
            # money. That needs .env, not a click.
            raise fail(403, "a non-local endpoint must be set in .env, not from the UI", guard="endpoint")
        values = {**read_overrides(runtime.settings.data_dir),
                  "base_url": base_url, "model": model, "context_window": window, **prices}
        write_overrides(runtime.settings.data_dir, values)
        runtime.settings = replace(runtime.settings, endpoint=candidate)
        if rebuild_model:
            runtime.model = build_endpoint_model(candidate)
        return endpoint_view()

    @app.post("/api/settings/test")
    async def settings_test():
        from app.server.probe import probe_endpoint

        return await probe_endpoint(runtime.model)

    # --- the built UI ------------------------------------------------------

    @app.get("/{path:path}")
    async def ui(path: str):
        if path.startswith("api/"):
            raise fail(404, "not found")
        index = ui_dist / "index.html"
        if not index.is_file():
            return JSONResponse({"error": "the UI is not built; run: npm --prefix ui ci && npm --prefix ui run build"},
                                status_code=503)
        target = (ui_dist / path).resolve()
        if path and target.is_file() and ui_dist.resolve() in target.parents:
            return FileResponse(target)
        return FileResponse(index, headers={"Cache-Control": "no-store"})

    return app
