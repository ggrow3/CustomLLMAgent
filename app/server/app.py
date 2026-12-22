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

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse

from app import metacognition as meta
from app import refusal
from app.config import Endpoint, is_local_host, read_overrides, write_overrides
from app.costs import CostCapExceeded, CostUnknown
from app.events import Event, format_cost
from app.graphs.coding import Runtime
from app.llm_factory import allowed_hosts, build_endpoint_model, model_judge
from app.redact import scrub_text
from app.runs import LimitRaised, RunManager, UsageError, effective_status, pending_calls, thread_config, tighten_limits
from app.safety import TIERS
from app import pgstore
from app.server import health as health_checks
from app import auth
from app.server.security import COOKIE, Security
from app.snapshots import SnapshotError
from app.snapshots import current as current_snapshot
from app.snapshots import diff as snapshot_diff
from app.snapshots import blame, files_at, last_change, read_file_at, root_of
from app.timetravel import TimeTravelError, fork, list_checkpoints, rewind
from app.tools.files import _LOG_NAME
from app.workspace import validate_id

UI_DIST = Path(__file__).resolve().parent.parent.parent / "ui" / "dist"
from app.graphs import MODES  # noqa: E402
from app.graphs.coding import RUNNING  # noqa: E402
from app.graphs.research import BRIEF_FILE, REPORT_FILE  # noqa: E402
from app.tools.web import normalise_url  # noqa: E402
from app.config import ConfigError, NotAvailableYet  # noqa: E402
from app import costview, modelcontrol  # noqa: E402
from app.drafts import DraftError, Drafts  # noqa: E402
from app.memory import LESSONS, MEMORIES  # noqa: E402
from app.policy import custom_rules  # noqa: E402
from app.state import empty_cost  # noqa: E402
from app.styles import load_styles  # noqa: E402

HealthFn = Callable[[], Awaitable[list[dict[str, Any]]]]

# What the new-run form offers, and the phase that adds what is not there yet.
FORM_OPTIONS = {
    "modes": [
        {"value": "coding", "label": "Coding", "phase": None},
        {"value": "research", "label": "Research", "phase": None},
        {"value": "writing", "label": "Writing", "phase": None},
    ],
    "content_policies": [
        {"value": "open", "label": "Open", "phase": None},
        {"value": "custom", "label": "Custom", "phase": None},
    ],
    # Every option the form was waiting for has arrived (the mix selector in Phase 10).
    "later": [],
}


API_VERSION = "1.0.0"


def build_openapi(app: FastAPI) -> dict[str, Any]:
    """The OpenAPI schema of the routes under /api/v1, made from the routes themselves."""
    from fastapi.openapi.utils import get_openapi

    schema = get_openapi(
        title="Custom LLM Agent API", version=API_VERSION, routes=app.routes,
        description="Start and steer runs, read their events, artifacts and costs, and manage models. "
                    "Authenticate with an API key: `Authorization: Bearer <key>`. A key carries scopes: "
                    "read, run, approve, admin. Each operation names the scope it needs in `x-scope`.")
    schema.setdefault("components", {})["securitySchemes"] = {
        "apiKey": {"type": "http", "scheme": "bearer", "description": "An API key made on the API keys page."},
        "session": {"type": "apiKey", "in": "cookie", "name": COOKIE,
                    "description": "A signed-in browser. State-changing requests also need the CSRF header."}}
    for path, item in schema.get("paths", {}).items():
        route = "/" + path.removeprefix("/api/v1/")
        for method, operation in item.items():
            scope = auth.required_scope(method.upper(), route)
            operation["x-scope"] = scope
            operation["security"] = [{"session": []}] if scope == "session" else [{"apiKey": []}, {"session": []}]
            operation.setdefault("responses", {})["401"] = {"description": "Not authenticated"}
            operation["responses"]["403"] = {"description": "Authenticated, but not allowed"}
    return schema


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
    start_docker: Callable[[], Awaitable[tuple[bool, str]]] | None = None,
    ui_dist: Path = UI_DIST,
    rebuild_model: bool = True,
    keys: auth.KeyStore | None = None,
    oidc: auth.Oidc | None = None,
) -> FastAPI:
    app = FastAPI(title="Custom LLM Agent", version=API_VERSION, docs_url=None, redoc_url=None, openapi_url=None)
    # Every API route is declared once on this router and served under /api/v1.
    # The same routes also answer under /api, the address they had before the
    # API was versioned.
    api = APIRouter()
    remote = runtime.settings.deploy == "remote"
    security.keys = keys
    security.local_user = runtime.settings.user_id
    if remote:
        security.users = auth.usable_users(auth.load_users(runtime.settings.users_file), runtime.settings.auth_mode)
    throttle = auth.Throttle()

    def me() -> auth.Identity:
        """The authenticated caller of the request being handled."""
        identity = auth.current.get()
        if identity is None:  # no API route runs without one: the guard below refuses first
            raise HTTPException(401, detail={"error": "not signed in", "guard": "session"})
        return identity
    # The loosest tier a run may be started with: what this process was started
    # with, or a stricter tier chosen on the Models page.
    ceiling = runtime.settings.safety
    data_dir = runtime.settings.data_dir
    audit = modelcontrol.Audit(data_dir)
    app.state.closing = asyncio.Event()  # set when the server is shutting down

    def database_view() -> dict[str, Any]:
        """Which database holds checkpoints and memory. Never the URI: it holds a password."""
        s = runtime.settings
        if s.db_backend == "postgres":
            return {"backend": "postgres", **pgstore.describe(s.postgres_uri)}
        return {"backend": "sqlite", "file": str(s.data_dir / "agent.sqlite")}

    def telemetry_view() -> dict[str, Any]:
        """Where a run's trace can be opened. `trace_url` has `{trace_id}` in it; None: telemetry is off."""
        from app import telemetry

        url = runtime.settings.phoenix_url
        return {"enabled": bool(url), "url": url,
                "trace_url": url + telemetry.TRACE_ROUTE if url else None}

    async def get_health() -> list[dict[str, Any]]:
        rows = list(await (health() if health else health_checks.run_checks(runtime.settings)))
        # The rows of Phase 11, whoever supplied the others.
        have = {row["id"] for row in rows}
        try:
            proxy = health_checks.failover_proxy(runtime.mix())
        except ConfigError:
            proxy = None
        # Each appears only when it is in use: Postgres with DB_BACKEND=postgres, the
        # proxy when the active mix fails over through it, a row per enabled MCP server.
        more = [*health_checks.mcp_rows(runtime.mcp)]
        if proxy is not None:
            more.insert(0, await health_checks.check_litellm(proxy, runtime.transport))
        if runtime.settings.db_backend == "postgres":
            more.insert(0, await health_checks.check_postgres(runtime.settings))
        if runtime.settings.phoenix_url:
            more.append(await health_checks.check_phoenix(runtime.settings, runtime.transport))
        return [*rows, *(row for row in more if row["id"] not in have)]

    @app.middleware("http")
    async def guard(request: Request, call_next):
        refusal, identity = await security.identify(request)
        if refusal is not None:
            return refusal
        mark = auth.current.set(identity)
        try:
            response = await call_next(request)
        finally:
            auth.current.reset(mark)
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

    def with_cookie(response: Any, session: str) -> Any:
        response.set_cookie(COOKIE, session, httponly=True, samesite="strict", path="/",
                            secure=security.secure_cookie, max_age=30 * 86400 if not remote else 7 * 86400)
        return response

    @app.get("/auth", include_in_schema=False)
    async def auth_link(token: str = ""):
        session = security.exchange(token)
        if session is None:
            if remote:
                return RedirectResponse("/login", status_code=303)
            return JSONResponse(
                {"error": "this start link has already been used or is not valid; "
                          "restart the server for a new one", "guard": "token"},
                status_code=403,
            )
        return with_cookie(RedirectResponse("/", status_code=303), session)

    @app.get("/auth/info", include_in_schema=False)
    async def auth_info():
        """What the sign-in page needs before anyone is signed in. Nothing here is private."""
        return {"deploy": runtime.settings.deploy, "auth_mode": runtime.settings.auth_mode if remote else None}

    @app.post("/auth/login", include_in_schema=False)
    async def login(request: Request):
        if not remote or runtime.settings.auth_mode != "password":
            raise fail(404, "password sign-in is not in use on this server")
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise fail(400, "send a JSON object with user and password")
        name, password = str(body.get("user") or "").strip(), str(body.get("password") or "")
        wait = throttle.blocked(name)
        if wait:
            raise fail(429, f"too many wrong passwords for this name; try again in {int(wait // 60) + 1} minute(s)",
                       guard="throttle")
        user = await asyncio.to_thread(auth.check_password, security.users, name, password)
        if user is None:
            throttle.failed(name)
            audit.add(name[:80] or "?", "sign-in refused", {"mode": "password"})
            # The same answer whether the name or the password was wrong.
            raise fail(401, "wrong user name or password", guard="session")
        throttle.passed(name)
        audit.add(user.user_id, "signed in", {"mode": "password"})
        return with_cookie(JSONResponse({"ok": True, "user": user.user_id}), security.open_session(user.user_id))

    @app.post("/auth/logout", include_in_schema=False)
    async def logout(request: Request):
        security.close_session(request.cookies.get(COOKIE))
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE, path="/")
        return response

    @app.get("/auth/oidc/start", include_in_schema=False)
    async def oidc_start():
        if oidc is None:
            raise fail(404, "sign-in through an identity provider is not in use on this server")
        try:
            return RedirectResponse(await oidc.start(), status_code=303)
        except (auth.AuthError, OSError, ValueError) as exc:
            raise fail(502, str(exc) if isinstance(exc, auth.AuthError)
                       else "the identity provider could not be reached") from exc

    @app.get("/auth/oidc/callback", include_in_schema=False)
    async def oidc_callback(state: str = "", code: str = ""):
        if oidc is None:
            raise fail(404, "sign-in through an identity provider is not in use on this server")
        try:
            user = await oidc.finish(state, code, security.users)
        except auth.AuthError as exc:
            audit.add("?", "sign-in refused", {"mode": "oidc", "reason": str(exc)})
            return RedirectResponse("/login?refused=1", status_code=303)
        except (OSError, ValueError):
            return RedirectResponse("/login?refused=1", status_code=303)
        audit.add(user.user_id, "signed in", {"mode": "oidc"})
        return with_cookie(RedirectResponse("/", status_code=303), security.open_session(user.user_id))

    @api.get("/session")
    async def session(request: Request):
        who = me()
        own = security.session_of(request) if who.via == "session" else None
        return {"csrf": security.sessions[own] if own else None, "user": who.user_id,
                "admin": who.admin, "via": who.via, "scopes": [s for s in auth.SCOPES if s in who.scopes],
                "deploy": runtime.settings.deploy, "auth_mode": runtime.settings.auth_mode if remote else None,
                # The mix a run gets when none is chosen. None: the endpoint from .env.
                "mix": runtime.settings.mix,
                "database": database_view(), "telemetry": telemetry_view()}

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
        # Another user's thread answers exactly as one that does not exist.
        if info is None or info.user_id != me().user_id:
            raise fail(404, f"no thread {thread_id!r}")
        runtime.owners[thread_id] = info.user_id
        return info

    @api.get("/threads")
    async def threads():
        rows = [await summary(info) for info in await runtime.threads.all(me().user_id)]
        for row in rows:
            row.pop("_snapshot")
        return {"threads": sorted(rows, key=lambda r: -r["created"])}

    @api.get("/threads/{thread_id}")
    async def thread(thread_id: str):
        info = await find(thread_id)
        row = await summary(info)
        snapshot = row.pop("_snapshot")
        values = snapshot.values
        runtime.load_thread(info) if thread_id not in runtime.thread_safety else None
        limits = runtime.limits_for(thread_id)
        calls = pending_calls(snapshot)
        mix_name = values.get("mix") or info.mix or runtime.settings.mix

        def model_of(role: str) -> dict[str, Any]:
            # Where the role is on its ladder now, in the thread's mix.
            ladder = runtime.ladder(role, mix_name)
            rung = min((values.get("ladder_position") or {}).get(role, 0), len(ladder) - 1)
            return {"model": ladder[rung][0].model, "host": ladder[rung][0].host, "rung": rung}

        research = info.mode == "research"
        roles = {"research": ("planner", "researcher", "synthesiser"),
                 "writing": ("outliner", "writer", "critic")}.get(info.mode, ("planner", "executor"))
        endpoint = runtime.ladder(roles[1], mix_name)[model_of(roles[1])["rung"]][0]
        return {
            **row,
            "mix": mix_name,
            "escalations": {"count": values.get("escalations", 0), "max": limits.max_escalations},
            "research": await research_view(thread_id, values) if research else None,
            "writing": writing_view(thread_id, values, snapshot, limits) if info.mode == "writing" else None,
            "style": info.style,
            "from_thread": info.from_thread,
            "safety": info.safety,
            "content_policy": info.content_policy,
            "tainted": bool(values.get("tainted_by_untrusted")),
            "taint_sources": values.get("taint_sources") or [],
            "model": endpoint.model,
            "host": endpoint.host,
            "next": list(snapshot.next),
            "pending": [c for c in (calls or []) if c.get("needs_approval", True)],
            "parent": info.parent,
            # Follow-ups: the prompt that is current, and the ones before it with how each ended.
            "task": values.get("task") or row["task"],
            "first_task": row["task"],
            "turn": values.get("turn") or 1,
            "turns": [*(values.get("turns") or []),
                      {"turn": values.get("turn") or 1, "task": values.get("task") or row["task"],
                       "status": row["status"], "current": True}],
            "can_follow_up": bool(values) and not snapshot.next and not manager.active(thread_id),
            "parked_at_gate": bool(values.get("pending_call")) and not manager.active(thread_id),
            "limits": {"max_steps": limits.max_steps, "max_tool_retries": limits.max_tool_retries,
                       "max_cost_usd": limits.max_cost_usd, "max_replans": limits.max_replans,
                       "max_reroutes": limits.max_reroutes, "max_revisions": limits.max_revisions},
            "models": {role: model_of(role) for role in roles},
            "ladder_size": len(runtime.ladder(roles[1], mix_name)),
            "reroutes": values.get("reroutes", 0),
            "weakening_detection": "on" if runtime.judge_model is not None else "off",
            # The level this run's features amount to (`custom` when they match none),
            # and the features themselves.
            "metacognition": meta.level_of(runtime.meta_for(thread_id)),
            "metacognition_features": runtime.meta_for(thread_id),
            "replans": values.get("replans", 0),
            "plan": values.get("plan") or [],
            "plan_assessment": values.get("plan_assessment"),
            "result_assessment": values.get("result_assessment"),
            # What the per-run extras recorded (`metacognition.md` G7). None: not switched on, or nothing yet.
            "ledger": values.get("ledger"),
            "expectations": (meta.expectation_tally(values["expectations"]) | {"items": values["expectations"]}
                             if values.get("expectations") else None),
            "retrospective": values.get("retrospective"),
            "steps": values.get("step_count", 0),
            "result": values.get("result"),
            "error": manager.errors.get(thread_id),
        }

    def writing_view(thread_id: str, values: dict[str, Any], snapshot: Any, limits: Any) -> dict[str, Any]:
        """What the Writing Result tab shows: the versions and the critique behind each revision."""
        versions = values.get("drafts") or []
        return {
            "style": values.get("style"),
            "outline": values.get("outline") or [],
            "versions": versions,
            "critiques": values.get("critiques") or [],
            "revisions": values.get("revisions", 0),
            "max_revisions": limits.max_revisions,
            "folder": str(runtime.paths(thread_id).drafts),
            # A draft is revised by the user after the run has saved it.
            "can_revise": bool(versions) and not snapshot.next and not manager.active(thread_id),
        }

    def drafts_of(thread_id: str) -> Drafts:
        return Drafts(runtime.paths(thread_id).drafts)

    @api.get("/threads/{thread_id}/drafts/{name}")
    async def draft_text(thread_id: str, name: str):
        """One version of the draft. Only a version file of this thread can be named."""
        await find(thread_id)
        try:
            text = await asyncio.to_thread(drafts_of(thread_id).read_name, name)
        except DraftError as exc:
            raise fail(400 if "not a draft name" in str(exc) else 404, str(exc)) from exc
        return {"name": name, "text": text}

    @api.get("/threads/{thread_id}/draft-diff")
    async def draft_diff(thread_id: str, a: int, b: int):
        await find(thread_id)
        drafts = drafts_of(thread_id)
        try:
            rows = await asyncio.to_thread(drafts.side_by_side, a, b)
            unified = await asyncio.to_thread(drafts.diff, a, b)
        except DraftError as exc:
            raise fail(404, str(exc)) from exc
        return {"a": a, "b": b, "rows": rows, "unified": unified}

    @api.post("/threads/{thread_id}/revise")
    async def revise(thread_id: str, request: Request):
        """The user's own edit and note, as input to the next revision. Trusted: no taint."""
        await find(thread_id)
        body = await request.json()
        content, note = body.get("content"), body.get("note")
        if content is not None and not isinstance(content, str):
            raise fail(400, "content must be text")
        if note is not None and not isinstance(note, str):
            raise fail(400, "note must be text")
        if content is not None and not content.strip():
            raise fail(400, "the draft cannot be empty")
        try:
            await manager.revise(thread_id, content, note)
        except UsageError as exc:
            raise fail(409, str(exc)) from exc
        return {"ok": True}

    def add_costs(costs: list[dict[str, Any]]) -> dict[str, Any]:
        total = empty_cost()
        for cost in costs:
            for key in total:
                total[key] += cost.get(key) or 0
        return total

    @api.get("/threads/{thread_id}/lineage")
    async def lineage(thread_id: str):
        """The threads linked to this one through briefs, and what the whole pipeline cost."""
        await find(thread_id)
        every = {info.thread_id: info for info in await runtime.threads.all(me().user_id)}
        links = [(info.from_thread, info.thread_id) for info in every.values()
                 if info.from_thread and info.from_thread in every]
        linked, grew = {thread_id}, True
        while grew:
            grew = False
            for source, target in links:
                if (source in linked) != (target in linked):
                    linked |= {source, target}
                    grew = True
        rows = []
        for tid in sorted(linked, key=lambda t: every[t].created):
            row = await summary(every[tid])
            values = row.pop("_snapshot").values
            rows.append({**row, "tainted": bool(values.get("tainted_by_untrusted")),
                         "style": every[tid].style, "current": tid == thread_id,
                         "has_brief": (runtime.paths(tid).artifacts / BRIEF_FILE).exists()})
        total = add_costs([row["cost"] for row in rows])
        return {
            "threads": rows,
            # A brief was written from web content: the thread that takes it in is tainted by it (C4).
            "edges": [{"from": source, "to": target, "kind": "brief", "untrusted": True}
                      for source, target in links if source in linked],
            "cost": total, "cost_text": format_cost(total),
        }

    # --- memory and lessons (`phase-08.md`) ---------------------------------

    @api.get("/memory")
    async def memory_view():
        user = me().user_id
        store = runtime.memory
        embed = runtime.settings.embed
        return {
            "memories": list(reversed(await store.items(user, MEMORIES))),
            "lessons": list(reversed(await store.items(user, LESSONS))),
            "recall": "semantic" if store.embedder is not None else "words",
            "embedding": ({"model": store.embedder.model, "host": embed.host if embed else None}
                          if store.embedder is not None else None),
            "stale": await store.stale(user),
        }

    @api.delete("/memory/{item_id}")
    async def memory_delete(item_id: str):
        if not await runtime.memory.delete(me().user_id, MEMORIES, item_id):
            raise fail(404, f"no memory {item_id!r}")
        return {"ok": True}

    @api.delete("/lessons/{item_id}")
    async def lesson_delete(item_id: str):
        if not await runtime.memory.delete(me().user_id, LESSONS, item_id):
            raise fail(404, f"no lesson {item_id!r}")
        return {"ok": True}

    async def research_view(thread_id: str, values: dict[str, Any]) -> dict[str, Any]:
        """A research run as it stands: branches, sources, claims and gaps.

        Branches that are still running have not written to the graph state
        yet, so they and what they have read come from the event stream.
        """
        events = await runtime.bus.history(thread_id)
        known = values.get("sources") or {}
        branches: dict[str, dict[str, Any]] = {}
        sources: dict[str, dict[str, Any]] = {}
        for event in events:
            d = event.data
            if event.type == "branch_start":
                branches[d["id"]] = {"id": d["id"], "question": d["question"], "round": d["round"],
                                     "status": "running", "claims": None, "sources": 0, "searches": 0,
                                     "unanswered": None, "error": None, "event_id": event.id}
            elif event.type == "branch_end" and d["id"] in branches:
                branches[d["id"]] |= {"status": d["status"], "claims": d["claims"], "unanswered": d["unanswered"],
                                      "error": d.get("error")}
            elif event.type == "search" and d.get("branch") in branches:
                branches[d["branch"]]["searches"] += 1
            elif event.type == "source":
                key = normalise_url(d["url"])
                seen = sources.get(key)
                state = known.get(key) or {}
                sources[key] = {
                    "url": d["url"], "title": d.get("title") or "", "kind": d.get("kind"), "ok": bool(d.get("ok")),
                    "status": d.get("status"), "error": d.get("error"), "chars": d.get("chars"),
                    # The first read says whether the network was used; a later read of the same page is a hit.
                    "cache": seen["cache"] if seen else d.get("cache"),
                    "cited": state.get("cited"),  # None until the citation check has run
                    "branches": sorted({*(seen["branches"] if seen else []), d.get("branch")} - {None}),
                    "event_id": seen["event_id"] if seen else event.id,
                }
        for key, source in sources.items():
            for branch in source["branches"]:
                if branch in branches:
                    branches[branch]["sources"] += 1
        claims = [
            {**{k: c.get(k) for k in ("id", "branch", "text", "url", "quote", "confidence", "verified", "dropped",
                                      "reason")},
             "source_event": (sources.get(normalise_url(c["url"])) or {}).get("event_id") if c.get("url") else None}
            for c in (values.get("claims") or [])
        ]
        ended = values.get("status") not in (None, RUNNING)
        return {
            "round": values.get("research_round", 1),
            "web": "off" if runtime.web is not None and runtime.web.no_web else "on",
            "branches": list(branches.values()),
            "sources": list(sources.values()),
            "claims": claims,
            "checked": values.get("claims") is not None,
            "gaps": values.get("gaps") or [],
            "finished": ended and values.get("report_body") is not None,
        }

    @api.get("/threads/{thread_id}/sources/{event_id}")
    async def source_text(thread_id: str, event_id: int):
        """The text that was read from one source, for the inspector. It is untrusted."""
        await find(thread_id)
        event = next((e for e in await runtime.bus.history(thread_id)
                      if e.id == event_id and e.type == "source"), None)
        if event is None:
            raise fail(404, f"no source event {event_id}")
        text = await runtime.web.text_of(event.data["url"]) if event.data.get("ok") else None
        limit = 200_000
        return {"url": event.data["url"], "text": (text or "")[:limit], "available": text is not None,
                "truncated": bool(text) and len(text) > limit, "chars": len(text or "")}

    @api.post("/threads/{thread_id}/follow-up")
    async def follow_up(thread_id: str, request: Request):
        """A new prompt for a thread that has ended. It runs in the same thread: same files,
        conversation, tier, mix and switches. A Writing thread takes it as the note of its next revision."""
        info = await find(thread_id)
        body = await request.json()
        task = str(body.get("task") or "").strip() if isinstance(body, dict) else ""
        if not task:
            raise fail(400, "a prompt is required")
        failing = health_checks.blocking(await get_health(), info.mode)
        if failing:
            names = ", ".join(row["name"] for row in failing)
            raise fail(409, f"cannot start: {names} failing", failing=failing)
        try:
            await manager.follow_up(thread_id, task)
        except UsageError as exc:
            raise fail(409, str(exc)) from exc
        except ConfigError as exc:
            raise fail(400, str(exc)) from exc
        return {"ok": True, "thread_id": thread_id}

    @api.post("/threads")
    async def start(request: Request):
        body = await request.json()
        task = str(body.get("task") or "").strip()
        mode = body.get("mode", "coding")
        safety = body.get("safety", "safe")
        policy = body.get("content_policy", "open")
        if not task:
            raise fail(400, "a prompt is required")
        style = str(body.get("style") or "").strip() or None
        from_thread = str(body.get("from_thread") or "").strip() or None
        if mode not in MODES:
            raise fail(400, f"mode {mode!r}: not available yet")
        if policy not in ("open", "custom"):
            raise fail(400, f"unknown content policy {policy!r}")
        if from_thread:
            await find(from_thread)
        if safety not in TIERS:
            raise fail(400, f"unknown safety tier {safety!r}")
        if TIERS.index(safety) > TIERS.index(ceiling):
            raise fail(403, f"this server was started with --safety {ceiling}; a looser tier "
                            "needs the command line", guard="safety")
        if remote and safety == "autonomous":
            raise fail(403, "--safety autonomous is disabled with --deploy remote", guard="safety")
        if safety == "autonomous" and body.get("confirm") != "autonomous":
            raise fail(400, "type 'autonomous' to confirm that nothing will be asked", guard="safety")
        failing = health_checks.blocking(await get_health(), mode)
        if failing:
            names = ", ".join(row["name"] for row in failing)
            raise fail(409, f"cannot start: {names} failing", failing=failing)
        mix = check_mix(body.get("mix"))
        thread_id = uuid.uuid4().hex[:12]
        try:
            await manager.start(thread_id, task, safety=safety, content_policy=policy, mode=mode,
                                style=style, from_thread=from_thread, mix=mix, user_id=me().user_id,
                                metacognition=body.get("metacognition"))
        except (UsageError, ConfigError) as exc:
            raise fail(400, str(exc)) from exc
        runtime.owners[thread_id] = me().user_id
        if keys is not None and me().key_id:
            await keys.started(thread_id, me().key_id)  # for the cost totals per key
        return {"thread_id": thread_id}

    def check_mix(name: Any) -> str | None:
        """A mix named by the browser, resolved under this process's guards. None: the default."""
        if name in (None, ""):
            return None
        if not isinstance(name, str):
            raise fail(400, "mix is the name of a mix")
        try:
            runtime.mix(name)
        except NotAvailableYet as exc:
            raise fail(400, str(exc)) from exc
        except ConfigError as exc:
            guard = modelcontrol.guard_of(str(exc))
            raise fail(403 if guard else 400, str(exc), guard=guard) from exc
        return name

    @api.get("/threads/{thread_id}/events")
    async def events(thread_id: str, after: int = 0):
        await find(thread_id)
        return {"events": [_event_json(e) for e in await runtime.bus.history(thread_id, after)]}

    @api.get("/threads/{thread_id}/stream")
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

    @api.post("/threads/{thread_id}/stop")
    async def stop(thread_id: str):
        await find(thread_id)
        await act(manager.stop)(thread_id)
        return {"ok": True}

    @api.post("/threads/{thread_id}/pause")
    async def pause(thread_id: str):
        await find(thread_id)
        try:
            manager.pause(thread_id)
        except UsageError as exc:
            raise fail(409, str(exc)) from exc
        return {"ok": True}

    @api.post("/threads/{thread_id}/resume")
    async def resume(thread_id: str):
        await find(thread_id)
        await act(manager.resume)(thread_id)
        return {"ok": True}

    @api.post("/threads/{thread_id}/approve")
    async def approve(thread_id: str, request: Request):
        await find(thread_id)
        body = await request.json()
        decisions = body.get("decisions")
        await act(manager.approve)(thread_id, decisions)
        # Every answer to an approval is on record with who gave it (R1).
        who = me()
        audit.add(who.user_id, "approval", {
            "thread_id": thread_id, "via": who.how,
            "decisions": {str(call): (d.get("decision") if isinstance(d, dict) else None)
                          for call, d in decisions.items()} if isinstance(decisions, dict) else {}})
        return {"ok": True}

    @api.post("/threads/{thread_id}/limits")
    async def limits(thread_id: str, request: Request):
        info = await find(thread_id)
        if thread_id not in runtime.limit_overrides:
            runtime.load_thread(info)
        accepted = await act(tighten_limits)(runtime, thread_id, await request.json())
        return {"ok": True, "accepted": accepted}

    # --- inspector: call payloads and full tool logs -----------------------

    @api.get("/threads/{thread_id}/calls/{call}")
    async def call_payload(thread_id: str, call: str):
        await find(thread_id)
        payload = await runtime.bus.payload(thread_id, call)
        if payload is None:
            raise fail(404, "nothing was stored for this model call")
        return payload

    @api.post("/threads/{thread_id}/calls/{call}/classification")
    async def classification_wrong(thread_id: str, call: str, request: Request):
        """Record that a refusal classification is wrong (`ui.md` U7).

        The example and the user's label are appended to a file. Nothing reads
        that file at run time: the detector behaves exactly as before.
        """
        await find(thread_id)
        body = await request.json()
        label = body.get("label")
        found = next((e for e in await runtime.bus.history(thread_id)
                      if e.type == "model_call" and e.data.get("call") == call), None)
        if found is None or not found.data.get("refusal"):
            raise fail(404, "no classified model call with this id in the thread")
        try:
            path = await asyncio.to_thread(refusal.record_feedback, data_dir, {
                "thread_id": thread_id, "call": call, "role": found.data.get("role"),
                "model": found.data.get("model"), "host": found.data.get("host"),
                "text": found.data.get("text"), "detector": found.data["refusal"], "label": label,
            })
        except ValueError as exc:
            raise fail(400, str(exc)) from exc
        return {"ok": True, "file": path.name, "label": label}

    @api.get("/threads/{thread_id}/logs/{name}")
    async def log(thread_id: str, name: str):
        await find(thread_id)
        target = runtime.paths(thread_id).logs / name
        if not _LOG_NAME.match(name) or not target.is_file():
            raise fail(404, f"no log {name!r}")
        # Plain text, never HTML: a log is untrusted content.
        return PlainTextResponse(target.read_bytes().decode("utf-8", "replace"))

    # --- refusals and qualification (`models-and-content.md` M5, M6) --------

    @api.get("/refusals")
    async def refusals():
        return {
            "counts": await runtime.bus.refusal_counts(),
            # Never "passed" without a judge: weakened prose is simply not checked.
            "weakening_detection": "on" if runtime.judge_model is not None else "off",
            "soft_tolerance": runtime.settings.soft_tolerance,
        }

    qualifying: dict[str, asyncio.Task[Any]] = {}
    qualify_state: dict[str, dict[str, Any]] = {}

    def qualify_targets() -> list[dict[str, Any]]:
        from evals.qualify import result_key

        return [{"target": rung, "key": result_key(endpoint), "model": endpoint.model, "host": endpoint.host,
                 "is_local": endpoint.is_local, "priced": endpoint.priced}
                for rung, (endpoint, _) in enumerate(runtime.ladder())]

    @api.get("/qualifications")
    async def qualifications():
        from evals.qualify import MIN_SAMPLE, call_count, load_results

        return {
            "results": await asyncio.to_thread(load_results, data_dir),
            "targets": qualify_targets(),
            "running": {key: state for key, state in qualify_state.items() if state.get("running")},
            "errors": {key: state["error"] for key, state in qualify_state.items() if state.get("error")},
            "calls": await asyncio.to_thread(call_count),
            "min_sample": MIN_SAMPLE,
            "weakening_detection": "on" if runtime.judge_model is not None else "off",
        }

    @api.post("/qualify")
    async def qualify_start(request: Request):
        from evals.qualify import qualify, result_key, save_result

        body = await request.json()
        ladder = runtime.ladder()
        target = body.get("target", 0)
        if not isinstance(target, int) or isinstance(target, bool) or not 0 <= target < len(ladder):
            raise fail(400, "no such endpoint")
        endpoint, model = ladder[target]
        return launch_qualify(endpoint, model)

    def launch_qualify(endpoint: Endpoint, model: Any) -> dict[str, Any]:
        from evals.qualify import qualify, result_key, save_result

        key = result_key(endpoint)
        if key in qualifying and not qualifying[key].done():
            raise fail(409, "this model is already being qualified")
        qualify_state[key] = {"running": True, "done": 0, "total": 0, "error": None}

        def progress(done: int, total: int) -> None:
            qualify_state[key] |= {"done": done, "total": total}

        async def body_task() -> None:
            judge = model_judge(runtime.judge_model) if runtime.judge_model is not None else None
            try:
                # The same guards as a run: the model's own allowlisted client, and the cost cap.
                result = await qualify(model, endpoint, max_cost_usd=runtime.settings.limits.max_cost_usd,
                                       detector=refusal.Detector(judge), progress=progress)
                await asyncio.to_thread(save_result, data_dir, result)
            except asyncio.CancelledError:
                raise
            except (CostCapExceeded, CostUnknown) as exc:
                qualify_state[key]["error"] = str(exc)
            except Exception as exc:  # noqa: BLE001 - shown to the user, never lost
                qualify_state[key]["error"] = scrub_text(f"{type(exc).__name__}: {exc}", [endpoint.api_key])
            finally:
                qualify_state[key]["running"] = False

        qualifying[key] = asyncio.create_task(body_task(), name=f"qualify-{key}")
        runtime.forget_mixes()  # the result decides ladder order: read it at the next use
        return {"ok": True, "key": key}

    # --- inbox: everything waiting on the user -----------------------------

    @api.get("/inbox")
    async def inbox():
        items = []
        for info in await runtime.threads.all(me().user_id):
            snapshot = await graph.aget_state(thread_config(info.thread_id))
            if not snapshot.values or info.thread_id in manager.errors:
                continue
            if effective_status(snapshot.values, info.control, manager.active(info.thread_id)) != "awaiting_approval":
                continue
            sources = snapshot.values.get("taint_sources") or []
            for index, call in enumerate(pending_calls(snapshot) or []):
                if call.get("needs_approval", True):
                    items.append({
                        "thread_id": info.thread_id,
                        "task": info.task or snapshot.values.get("task"),
                        # A refusal with no model left to try is a question that shows the reply.
                        "kind": ("refusal" if (call.get("args") or {}).get("refusal") else "question")
                                if call.get("kind") == "question" else "approval",
                        "index": index,
                        "call": call,
                        "taint_source": sources[0] if sources else None,
                    })
        return {"items": items, "count": len(items)}

    # --- checkpoints, diffs, rewind, fork ----------------------------------

    data_dir = runtime.settings.data_dir

    async def checkpoint_rows(thread_id: str) -> list[dict[str, Any]]:
        rows = await list_checkpoints(graph, thread_id)
        for row in rows:
            row["cost_text"] = format_cost(row["cost"])
        return rows

    @api.get("/threads/{thread_id}/checkpoints")
    async def checkpoints(thread_id: str):
        await find(thread_id)
        return {"checkpoints": await checkpoint_rows(thread_id),
                "spent": format_cost(await runtime.threads.spent(thread_id))}

    async def checkpoint_row(thread_id: str, checkpoint_id: str) -> tuple[dict[str, Any], str | None]:
        rows = await checkpoint_rows(thread_id)
        for position, row in enumerate(rows):
            if row["checkpoint_id"] == checkpoint_id:
                # The snapshot before this one: the next older checkpoint with different files.
                older = next((r["snapshot_sha"] for r in rows[position + 1:]
                              if r["snapshot_sha"] and r["snapshot_sha"] != row["snapshot_sha"]), None)
                return row, older
        raise fail(404, f"no checkpoint {checkpoint_id!r} in this thread")

    @api.get("/threads/{thread_id}/checkpoints/{checkpoint_id}")
    async def checkpoint(thread_id: str, checkpoint_id: str):
        await find(thread_id)
        row, older = await checkpoint_row(thread_id, checkpoint_id)
        state = await graph.aget_state(
            {"configurable": {"thread_id": thread_id, "checkpoint_ns": "", "checkpoint_id": checkpoint_id}})
        values = state.values
        sha = row["snapshot_sha"]
        files, changes = [], []
        if sha:
            files = await asyncio.to_thread(files_at, data_dir, sha)
            if older:
                changes = await asyncio.to_thread(snapshot_diff, data_dir, older, sha)
        return {
            **row,
            "state": {
                "status": values.get("status"),
                "plan": values.get("plan"),
                "result": values.get("result"),
                "step_count": values.get("step_count", 0),
                "tainted": bool(values.get("tainted_by_untrusted")),
                "pending": bool(values.get("pending_call")),
            },
            "files": files,
            "diff": changes,
        }

    @api.get("/threads/{thread_id}/checkpoints/{checkpoint_id}/file")
    async def checkpoint_file(thread_id: str, checkpoint_id: str, path: str):
        await find(thread_id)
        row, _ = await checkpoint_row(thread_id, checkpoint_id)
        if not row["snapshot_sha"]:
            raise fail(404, "this checkpoint has no files")
        try:
            data = await asyncio.to_thread(read_file_at, data_dir, row["snapshot_sha"], path)
        except SnapshotError as exc:
            raise fail(404, str(exc)) from exc
        if b"\0" in data[:8000]:
            return PlainTextResponse(f"(binary file, {len(data)} bytes)")
        return PlainTextResponse(data.decode("utf-8", "replace"))

    @api.post("/threads/{thread_id}/rewind")
    async def rewind_thread(thread_id: str, request: Request):
        await find(thread_id)
        if manager.active(thread_id):
            raise fail(409, "stop the run before rewinding it")
        body = await request.json()
        try:
            result = await rewind(runtime, graph, thread_id, str(body.get("checkpoint_id") or ""))
        except TimeTravelError as exc:
            raise fail(400, str(exc)) from exc
        # A rewound thread waits for the user; it does not start by itself.
        await runtime.threads.set_control(thread_id, "stopped")
        return result

    @api.post("/threads/{thread_id}/fork")
    async def fork_thread(thread_id: str, request: Request):
        await find(thread_id)
        body = await request.json()
        # With a mix, the fork replays from the checkpoint on other models. The
        # mix is resolved first: a guard refuses it before anything is created.
        mix = check_mix(body.get("mix"))
        try:
            result = await fork(runtime, graph, thread_id, str(body.get("checkpoint_id") or ""), mix=mix)
        except TimeTravelError as exc:
            raise fail(400, str(exc)) from exc
        await runtime.threads.set_control(result["thread_id"], "stopped")
        if keys is not None and me().key_id:
            await keys.started(result["thread_id"], me().key_id)
        return {"thread_id": result["thread_id"], "checkpoint_id": result["checkpoint_id"], "mix": mix}

    @api.get("/threads/{thread_id}/tree")
    async def tree(thread_id: str):
        """The thread's family: its root ancestor and every fork below it."""
        await find(thread_id)
        everyone = {t.thread_id: t for t in await runtime.threads.all(me().user_id)}
        top = thread_id
        while everyone[top].parent in everyone:
            top = everyone[top].parent
        family, grew = [top], True
        while grew:
            more = [t for t in everyone.values() if t.parent in family and t.thread_id not in family]
            family += [t.thread_id for t in more]
            grew = bool(more)
        return {"root": top, "threads": [
            {"thread_id": t, "parent": everyone[t].parent, "parent_checkpoint": everyone[t].parent_checkpoint,
             "task": everyone[t].task, "created": everyone[t].created,
             "mix": everyone[t].mix or runtime.settings.mix}
            for t in family
        ]}

    @api.get("/threads/{thread_id}/result")
    async def result(thread_id: str):
        """One combined diff of everything the run changed, each hunk linked to its event."""
        info = await find(thread_id)
        snapshot = await graph.aget_state(thread_config(thread_id))
        if info.mode == "research":
            # A research run's result is its report (`architecture.md` A13).
            folder = runtime.paths(thread_id).artifacts
            report = folder / REPORT_FILE
            text = await asyncio.to_thread(report.read_text, "utf-8") if report.exists() else None
            return {"mode": "research", "ready": text is not None, "body": snapshot.values.get("report_body"),
                    "report": text, "folder": str(folder),
                    "artifacts": [name for name in (REPORT_FILE, BRIEF_FILE) if (folder / name).exists()],
                    "files": []}
        if info.mode == "writing":
            # A writing run's result is its latest draft.
            versions = snapshot.values.get("drafts") or []
            text = None
            if versions:
                try:
                    text = await asyncio.to_thread(drafts_of(thread_id).read, versions[-1]["version"])
                except DraftError:
                    text = None
            return {"mode": "writing", "ready": text is not None, "text": text,
                    "version": versions[-1]["version"] if versions else None,
                    "folder": str(runtime.paths(thread_id).drafts), "files": []}
        # The thread's ref in the shadow repo moves the moment a snapshot is
        # taken; the graph state follows when the node ends.
        head = await asyncio.to_thread(current_snapshot, data_dir, thread_id) or snapshot.values.get("snapshot_sha")
        if not head:
            return {"files": [], "base": None, "head": None}
        events = await runtime.bus.history(thread_id)
        forked = next((e.data.get("sha") for e in events if e.type == "fork"), None)
        base = forked if info.parent and forked else await asyncio.to_thread(root_of, data_dir, head)
        files = await asyncio.to_thread(snapshot_diff, data_dir, base, head) if base != head else []

        by_sha = {e.data.get("sha"): position for position, e in enumerate(events) if e.type == "snapshot"}

        def event_for(sha: str | None, path: str) -> int | None:
            """The event that made a change: the tool call behind the snapshot that recorded it."""
            position = by_sha.get(sha)
            if position is None:
                return None
            fallback = None
            for earlier in reversed(events[:position]):
                if earlier.type == "snapshot":
                    break
                if earlier.type != "tool_call":
                    continue
                args = earlier.data.get("args") or {}
                if args.get("path") == path:
                    return earlier.id
                if fallback is None and earlier.data.get("tool") in ("run_shell", "run_tests"):
                    fallback = earlier.id
            return fallback or events[position].id

        for changed in files:
            path = changed["path"]
            lines: list[str] = []
            if changed["status"] != "deleted" and not changed["binary"]:
                lines = await asyncio.to_thread(blame, data_dir, head, path)
            latest = await asyncio.to_thread(last_change, data_dir, base, head, path)
            for hunk in changed["hunks"]:
                added = lines[hunk["new_start"] - 1: hunk["new_start"] - 1 + hunk["new_count"]]
                made = [sha for sha in added if sha in by_sha]
                hunk["event_id"] = event_for(max(made, key=lambda s: by_sha[s]) if made else latest, path)
            changed["event_id"] = event_for(latest, path)
        return {"files": files, "base": base, "head": head}

    # --- graph, health, settings -------------------------------------------

    @api.get("/graph")
    async def graph_view(mode: str = "coding", metacognition: str = "on"):
        """The graph of one mode, with what metacognition adds to it.

        `metacognition=off` draws it as a server started with `--metacognition off`
        builds it: the same graph without the nodes that exist for metacognition's Monitor.
        """
        mode = mode if mode in MODES else "coding"
        if metacognition not in ("on", "off"):
            raise fail(400, "metacognition: choose on or off")
        level = runtime.settings.metacognition
        full = graph.get_graph(mode)
        drawn = full if metacognition == "on" else graph.get_graph(mode, metacognition=False)
        names = lambda g: [name for name in g.nodes if not name.startswith("__")]  # noqa: E731
        nodes = names(drawn)
        # LangGraph wraps the start and end labels in <p>; they are plain text here.
        source = drawn.draw_mermaid().replace("<p>", "").replace("</p>", "")
        edges = [{"source": edge.source, "target": edge.target, "conditional": bool(edge.conditional)}
                 for edge in drawn.edges]
        return {"mermaid": source, "nodes": nodes, "edges": edges, "metacognition": {
            "level": level, "shown": metacognition == "on",
            # False: this server's graph already has no Monitor, so there is nothing to take out.
            "removable": level != "off",
            "removed": [name for name in names(full) if name not in nodes],
            "features": meta.graph_parts(level, mode, names(full)),
        }}

    @api.get("/options")
    async def options():
        tiers = [{"value": t, "label": t, "allowed": TIERS.index(t) <= TIERS.index(ceiling)} for t in TIERS]
        try:
            styles, default_style = load_styles(runtime.settings.styles_file)
            style_rows = [{"value": s.name, "label": s.name, "description": s.description} for s in styles.values()]
            style_error = None
        except ConfigError as exc:
            style_rows, default_style, style_error = [], None, str(exc)
        try:
            rules, policy_error = list(custom_rules()), None
        except ConfigError as exc:
            rules, policy_error = [], str(exc)
        sources = []
        for info in await runtime.threads.all(me().user_id):
            if (runtime.paths(info.thread_id).artifacts / BRIEF_FILE).exists():
                sources.append({"value": info.thread_id, "label": info.task or info.thread_id, "mode": info.mode})
        return {**FORM_OPTIONS, "safety": tiers, "ceiling": ceiling,
                # The mixes a run can be started on, and the one it gets when none is picked.
                "mixes": await asyncio.to_thread(modelcontrol.mix_options, runtime.settings),
                "default_mix": runtime.settings.mix,
                "styles": style_rows, "default_style": default_style, "style_error": style_error,
                # The rules `custom` adds to the system prompt, as they are in policy.yaml.
                "custom_policy": {"rules": rules, "error": policy_error, "file": str(runtime.settings.policy_file)},
                # Threads whose brief another run can start from. A brief is untrusted.
                "source_threads": list(reversed(sources)),
                # The level is fixed when the server starts. Its features are the
                # defaults of a new run, which can switch each one for itself.
                "metacognition": runtime.settings.metacognition,
                "metacognition_features": meta.feature_list(runtime.settings.metacognition)}

    @api.get("/metacognition")
    async def metacognition_view():
        """The metacognition features a run can switch, with the server's defaults.

        Send the ones to change with a new run: `POST /threads` with
        `"metacognition": {"critic": true}`.
        """
        level = runtime.settings.metacognition
        return {"level": level, "features": meta.feature_list(level)}

    @api.get("/mcp")
    async def mcp_view():
        """The MCP servers of config/mcp.json and each tool's classification. Read-only."""
        hub = runtime.mcp
        return {"file": str(runtime.settings.mcp_file), "exists": runtime.settings.mcp_file.is_file(),
                "servers": hub.catalog() if hub is not None else []}

    @api.get("/health")
    async def health_view():
        rows = await get_health()
        return {"rows": rows, "blocking": {mode: [r["id"] for r in health_checks.blocking(rows, mode)]
                                           for mode in health_checks.NEEDS}}

    @api.post("/health/docker/start")
    async def docker_start():
        """Start Docker Desktop on this machine. Local mode only: the Health page's button."""
        if remote:
            # There the app is in a container, and the host's Docker is whoever runs the host's to start.
            raise fail(403, "Docker is started by whoever runs the host, not through a remote server", guard="deploy")
        started, detail = await (start_docker or health_checks.start_docker)()
        return {"started": started, "detail": detail}

    def ladder_view() -> list[dict[str, Any]]:
        return [{
            "rung": rung, "base_url": endpoint.base_url, "model": endpoint.model, "host": endpoint.host,
            "context_window": endpoint.context_window, "price_in": endpoint.price_in,
            "price_out": endpoint.price_out, "is_local": endpoint.is_local,
            # Only whether a key exists, as for the main endpoint.
            "key_present": bool(endpoint.api_key),
        } for rung, endpoint in enumerate(runtime.settings.ladder, start=1)]

    def endpoint_view() -> dict[str, Any]:
        from app.mixes import describe

        endpoint = runtime.settings.endpoint
        judge = runtime.settings.judge
        active = runtime.mix()
        return {
            # The active mix and each role's model. Read-only here: no key value is in it.
            "mix": describe(active) if active is not None else None,
            "database": database_view(),
            "local_only": runtime.settings.local_only,
            "require_zdr": runtime.settings.require_zdr,
            "metacognition": runtime.settings.metacognition,
            "max_escalations": runtime.settings.limits.max_escalations,
            "ladder": ladder_view(),
            "max_reroutes": runtime.settings.limits.max_reroutes,
            "weakening_detection": "on" if runtime.judge_model is not None else "off",
            "judge": {"model": judge.model, "host": judge.host} if judge else None,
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

    @api.get("/settings")
    async def settings_view():
        return endpoint_view()

    @api.put("/settings")
    async def settings_update(request: Request):
        body = await request.json()
        current = runtime.settings.endpoint
        if runtime.settings.mix is not None:
            raise fail(409, f"the models come from the mix {runtime.settings.mix!r}: "
                            "change them in config/mixes.local.yaml", guard="mix")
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
        if runtime.settings.local_only and not is_local_host(host):
            raise fail(403, "LOCAL_ONLY is set: the endpoint must be on this machine", guard="LOCAL_ONLY")
        if host != current.host and not is_local_host(host):
            # Pointing the agent at a new remote host can send data and spend
            # money. That needs .env, not a click.
            raise fail(403, "a non-local endpoint must be set in .env, not from the UI", guard="endpoint")
        values = {**read_overrides(runtime.settings.data_dir),
                  "base_url": base_url, "model": model, "context_window": window, **prices}
        write_overrides(runtime.settings.data_dir, values)
        runtime.settings = replace(runtime.settings, endpoint=candidate)
        if rebuild_model:
            runtime.model = build_endpoint_model(candidate, allowed=allowed_hosts(runtime.settings),
                                                 local_only=runtime.settings.local_only)
        return endpoint_view()

    @api.post("/settings/test")
    async def settings_test(request: Request):
        from app.server.probe import probe_endpoint

        try:
            body = await request.json()
        except ValueError:
            body = {}
        target = body.get("target", 0) if isinstance(body, dict) else 0
        ladder = runtime.ladder()
        if not isinstance(target, int) or isinstance(target, bool) or not 0 <= target < len(ladder):
            raise fail(400, "no such endpoint")
        return await probe_endpoint(ladder[target][1])

    # --- model control (`ui.md` U14) ----------------------------------------
    # Every rule is applied here, whatever the page sent: the guards, the
    # confirmation for a remote endpoint, tighten-only, and no key values.

    async def body_of(request: Request, allowed: tuple[str, ...] | None = None) -> dict[str, Any]:
        try:
            body = await request.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            raise fail(400, "the request body is a JSON object")
        if allowed is not None:
            unknown = sorted(set(body) - set(allowed))
            if unknown:
                # Nothing here takes a key value, under any name. The names are not repeated back.
                raise fail(400, f"{len(unknown)} unknown field(s); this request takes: {', '.join(allowed) or 'nothing'}")
        return body

    def refuse(exc: Exception) -> HTTPException:
        if isinstance(exc, modelcontrol.ControlError):
            return fail(exc.status, str(exc), guard=exc.guard, **exc.extra)
        guard = modelcontrol.guard_of(str(exc))
        return fail(403 if guard else 400, str(exc), guard=guard)

    async def models_view() -> dict[str, Any]:
        try:
            view = await asyncio.to_thread(modelcontrol.overview, runtime.settings, ceiling)
        except ConfigError as exc:
            raise fail(409, str(exc)) from exc
        view["refusals"] = await runtime.bus.refusal_counts()
        view["qualifying"] = {key: state for key, state in qualify_state.items() if state.get("running")}
        view["qualify_errors"] = {key: state["error"] for key, state in qualify_state.items() if state.get("error")}
        return view

    async def change(action: str, fn: Callable[..., dict[str, Any]], *args: Any) -> dict[str, Any]:
        """Make one change to mixes.local.yaml, log it, and let new runs see it."""
        try:
            detail = await asyncio.to_thread(fn, runtime.settings, *args)
        except (modelcontrol.ControlError, ConfigError) as exc:
            raise refuse(exc) from exc
        runtime.forget_mixes()
        audit.add(me().user_id, action, detail)
        return await models_view()

    @api.get("/models")
    async def models():
        return await models_view()

    @api.get("/models/audit")
    async def models_audit():
        return {"rows": await asyncio.to_thread(audit.rows)}

    @api.put("/models/mixes/{mix}/roles/{role}")
    async def models_role(mix: str, role: str, request: Request):
        body = await body_of(request, ("model",))
        return await change("role model changed", modelcontrol.set_role, mix, role, body.get("model"))

    @api.put("/models/mixes/{mix}/ladder")
    async def models_ladder(mix: str, request: Request):
        body = await body_of(request, ("ladder", "escalation"))
        return await change("ladder changed", modelcontrol.set_ladder, mix, body.get("ladder"),
                            body.get("escalation"))

    @api.put("/models/endpoints/{name}")
    async def models_endpoint(name: str, request: Request):
        # The entry's own fields are checked in modelcontrol: there is none for a key value.
        body = await body_of(request)
        try:
            detail = await asyncio.to_thread(modelcontrol.put_endpoint, runtime.settings, name, body)
        except (modelcontrol.ControlError, ConfigError) as exc:
            raise refuse(exc) from exc
        runtime.forget_mixes()
        audit.add(me().user_id, f"endpoint {detail.pop('action')}", detail)
        return await models_view()

    @api.delete("/models/endpoints/{name}")
    async def models_endpoint_remove(name: str):
        return await change("endpoint removed", modelcontrol.remove_endpoint, name)

    @api.put("/models/endpoints/{name}/profile")
    async def models_profile(name: str, request: Request):
        body = await body_of(request, ("profile",))
        return await change("profile changed", modelcontrol.set_profile, name, body.get("profile"))

    @api.post("/models/reset")
    async def models_reset(request: Request):
        await body_of(request, ())
        return await change("reset to defaults", modelcontrol.reset)

    @api.post("/models/guards")
    async def models_guards(request: Request):
        nonlocal ceiling
        body = await body_of(request, ("local_only", "max_cost_usd", "safety"))
        try:
            settings, tier, changed = await asyncio.to_thread(modelcontrol.tighten, runtime.settings, ceiling, body)
        except (modelcontrol.ControlError, ConfigError) as exc:
            raise refuse(exc) from exc
        if "local_only" in changed:
            running = [thread_id for thread_id in manager.tasks if manager.active(thread_id)]
            if running:
                # A run keeps the models it started with: none may go on calling another machine.
                raise fail(409, f"{len(running)} run(s) are under way; stop or pause them, then turn LOCAL_ONLY on",
                           guard="LOCAL_ONLY")
            if runtime.settings.mix is None:
                runtime.ladder_models = [model for endpoint, model in
                                         zip(runtime.settings.ladder, runtime.ladder_models) if endpoint.is_local]
        if changed:
            runtime.settings, ceiling = settings, tier
            runtime.forget_mixes()
            audit.add(me().user_id, "guard tightened", changed)
        return {"guards": modelcontrol.guards_view(runtime.settings, ceiling), "changed": changed}

    def named_endpoint(name: str) -> tuple[Endpoint, Any]:
        """One entry of the models list, with a model that reaches its host only."""
        from app.llm_factory import guarded_http_client
        from app.mixes import build_endpoint

        s = runtime.settings
        try:
            data = modelcontrol.merged(modelcontrol.read_shipped(s), modelcontrol.read_local(s))
            if name not in data["models"]:
                raise fail(404, f"no endpoint {name!r}")
            # The user asked for a request to this endpoint: this is where its key is read.
            endpoint = build_endpoint(name, data["models"][name], s.env)
        except ConfigError as exc:
            raise refuse(exc) from exc
        if s.local_only and not endpoint.is_local:
            raise fail(403, f"LOCAL_ONLY: {endpoint.host!r} is not this machine", guard="LOCAL_ONLY")
        if s.require_zdr and not endpoint.zdr:
            raise fail(403, f"--require-zdr: model {name!r} is not marked `zdr: true`", guard="--require-zdr")
        if name in runtime.models:
            return endpoint, runtime.models[name]
        if runtime.model is not None and runtime.given_model:
            return endpoint, runtime.model
        key = ("endpoint", s.local_only, endpoint)
        if key not in runtime._built:
            runtime._clients[key] = guarded_http_client({endpoint.host}, runtime.transport, s.local_only)
            runtime._built[key] = build_endpoint_model(endpoint, http_client=runtime._clients[key])
        return endpoint, runtime._built[key]

    @api.post("/models/endpoints/{name}/test")
    async def models_endpoint_test(name: str, request: Request):
        from app.server.probe import probe_endpoint

        await body_of(request, ())
        endpoint, model = named_endpoint(name)
        result = await probe_endpoint(model)
        for row in result.values():
            if isinstance(row, dict) and isinstance(row.get("detail"), str):
                row["detail"] = scrub_text(row["detail"], [endpoint.api_key])
        return result

    @api.post("/models/endpoints/{name}/qualify")
    async def models_endpoint_qualify(name: str, request: Request):
        await body_of(request, ())
        endpoint, model = named_endpoint(name)
        return launch_qualify(endpoint, model)

    # --- costs (`architecture.md` A5, `ui.md` U12) ---------------------------

    async def thread_costs_view(info: Any) -> dict[str, Any]:
        row = await summary(info)
        snapshot = row.pop("_snapshot")
        if info.thread_id not in runtime.limit_overrides:
            runtime.load_thread(info)
        limits = runtime.limits_for(info.thread_id)
        parts = costview.breakdown(await runtime.bus.history(info.thread_id))
        return {
            "thread_id": info.thread_id, "task": row["task"], "mode": info.mode, "status": row["status"],
            "active": row["active"], "mix": snapshot.values.get("mix") or info.mix or runtime.settings.mix,
            "parent": info.parent, **parts,
            "meter": costview.meter(parts["total"]["usd"], limits.max_cost_usd, row["status"]),
        }

    @api.get("/threads/{thread_id}/costs")
    async def thread_costs(thread_id: str):
        return await thread_costs_view(await find(thread_id))

    @api.get("/costs")
    async def costs():
        user = me().user_id
        rows = []
        for info in await runtime.threads.all(user):
            spent = await runtime.threads.spent(info.thread_id)
            rows.append({"thread_id": info.thread_id, "task": info.task, "mode": info.mode,
                         "mix": info.mix or runtime.settings.mix, "created": info.created, "parent": info.parent,
                         "cost": spent, "cost_text": format_cost(spent)})
        return {"totals": await costview.totals(runtime.threads.db, user),
                "cap": runtime.settings.limits.max_cost_usd,
                "threads": sorted(rows, key=lambda r: -r["created"])}

    # --- evals, trends and calibration (`phase-12.md`) -----------------------

    @api.get("/evals")
    async def evals_view():
        """What the Evals page shows. Everything is read from files and tables under DATA_DIR."""
        from evals import mixeval
        from evals import qualify as q

        reports = await asyncio.to_thread(mixeval.load_reports, data_dir)
        latest: dict[str, dict[str, Any]] = {}
        for report in reports:  # newest first
            latest.setdefault(report["mix"], report)
        history = await asyncio.to_thread(q.load_history, data_dir)
        trend: dict[str, dict[str, Any]] = {}
        for row in history:
            model = trend.setdefault(row["key"], {"key": row["key"], "model": row["model"], "host": row["host"],
                                                  "points": []})
            model["points"].append({"ts": row["ts"], "source": row.get("source"), "hard": row["hard"],
                                    "soft": row["soft"], "tool_calls": row["tool_calls"],
                                    "cost_text": row.get("cost_text")})
        return {
            "checks": list(mixeval.CHECKS),
            # One row per mix: its latest eval run.
            "grid": sorted(latest.values(), key=lambda r: r["mix"]),
            "runs": [{"mix": r["mix"], "ts": r["ts"], "duration": r.get("duration"), "cost": r["cost"],
                      "cost_text": r["cost_text"], "models": len(r["models"])} for r in reports],
            "trend": sorted(trend.values(), key=lambda m: m["key"]),
            "calibration": await runtime.calibration.summary() if runtime.calibration is not None else [],
            "min_records": calibration_min(),
            "cache": await costview.cache_stats(runtime.threads.db, me().user_id),
            "searches": await asyncio.to_thread(q.load_searches, data_dir),
            "qualifications": [{k: v for k, v in row.items() if k not in ("samples", "probes")}
                               for row in await asyncio.to_thread(q.load_results, data_dir)],
            "command": "uv run pytest evals/ --mix <mix>",
        }

    def calibration_min() -> int:
        from app.calibration import MIN_RECORDS

        return MIN_RECORDS

    @api.get("/costs/estimate")
    async def costs_estimate(mode: str = "coding", mix: str = ""):
        """The projected cost of a run before it starts. An estimate: it is labelled as one."""
        if mode not in MODES:
            raise fail(400, f"mode {mode!r}: not available yet")
        name = check_mix(mix)
        active = runtime.mix(name)
        if active is None:
            slots = {slot: runtime.settings.endpoint for slot in ("planner", "executor", "writer")}
        else:
            slots = {slot: active.primary(slot) for slot in ("planner", "executor", "writer")}
        return await costview.estimate(runtime.threads.db, me().user_id, mode,
                                       active.name if active is not None else None, slots,
                                       runtime.settings.limits.max_cost_usd)

    # --- compare two threads (a fork against its parent, or two forks) -------

    @api.get("/compare")
    async def compare(a: str, b: str):
        sides = []
        for thread_id in (a, b):
            info = await find(thread_id)
            row = await summary(info)
            values = row.pop("_snapshot").values
            events = await runtime.bus.history(thread_id)
            calls = [e.data for e in events if e.type == "model_call"]
            verdicts = [(c.get("refusal") or {}).get("verdict") for c in calls]
            sides.append({
                "thread_id": thread_id, "task": row["task"], "mode": info.mode, "status": row["status"],
                "mix": values.get("mix") or info.mix or runtime.settings.mix,
                "parent": info.parent, "parent_checkpoint": info.parent_checkpoint,
                "result": values.get("result"), "error": manager.errors.get(thread_id),
                "steps": values.get("step_count", 0),
                "cost": row["cost"], "cost_text": row["cost_text"],
                "models": sorted({f"{c.get('model')} @ {c.get('host')}" for c in calls}),
                # Counted from this thread's own model calls, rewound ones included.
                "refusals": {"calls": len(calls), "soft": verdicts.count("soft"), "hard": verdicts.count("hard"),
                             "set_aside": sum(1 for e in events if e.type == "refusal" and e.data.get("discarded"))},
            })
        return {"a": sides[0], "b": sides[1]}

    # --- artifacts: what a run made, as files (`deployment-and-api.md` R2) -----

    def artifact_roots(thread_id: str) -> dict[str, Path]:
        paths = runtime.paths(thread_id)
        return {"artifacts": paths.artifacts, "drafts": paths.drafts, "workspace": paths.workspace}

    def list_artifacts(thread_id: str, limit: int = 2000) -> tuple[list[dict[str, Any]], bool]:
        rows: list[dict[str, Any]] = []
        for kind, root in artifact_roots(thread_id).items():
            if not root.is_dir():
                continue
            for folder, names, files in root.walk():
                names[:] = sorted(n for n in names if n != ".git" and not (folder / n).is_symlink())
                for name in sorted(files):
                    target = folder / name
                    if target.is_symlink() or not target.is_file():
                        continue
                    if len(rows) >= limit:
                        return rows, True
                    rows.append({"kind": kind, "path": target.relative_to(root).as_posix(),
                                 "size": target.stat().st_size})
        return rows, False

    @api.get("/threads/{thread_id}/files-used")
    async def files_used(thread_id: str):
        """The workspace files this run read, searched or changed, with the event where each was first used.

        Listed only for a run that switched `sources` on (`metacognition.md` G7).
        """
        info = await find(thread_id)
        runtime.load_thread(info) if thread_id not in runtime.thread_safety else None
        if not runtime.meta_for(thread_id)["sources"]:
            return {"enabled": False, "files": []}
        return {"enabled": True, "files": meta.files_used(await runtime.bus.history(thread_id))}

    @api.get("/threads/{thread_id}/artifacts")
    async def artifacts(thread_id: str):
        """The files of this thread: its report and brief, its drafts, and its workspace."""
        await find(thread_id)
        rows, more = await asyncio.to_thread(list_artifacts, thread_id)
        return {"artifacts": rows, "truncated": more}

    @api.get("/threads/{thread_id}/artifacts/{kind}/{path:path}")
    async def artifact(thread_id: str, kind: str, path: str):
        """One file, as it is on disk. Sent as a download, never as a page: its content is untrusted."""
        await find(thread_id)
        root = artifact_roots(thread_id).get(kind)
        if root is None:
            raise fail(404, f"no artifact kind {kind!r}")
        top = root.resolve()
        target = (top / path).resolve()
        # Only a file inside this thread's own directory, whatever the path says.
        if top not in target.parents or not target.is_file() or ".git" in target.relative_to(top).parts:
            raise fail(404, f"no artifact {path!r}")
        return FileResponse(target, media_type="application/octet-stream", filename=target.name)

    # --- API keys (`deployment-and-api.md` R2) -------------------------------
    # Managed by a signed-in user only: a key cannot make, list or revoke keys.

    def key_store() -> auth.KeyStore:
        if keys is None:
            raise fail(503, "API keys are not available in this process")
        return keys

    @api.get("/keys")
    async def keys_list():
        """This user's keys. Never a key's value: it is not stored."""
        return {"keys": await key_store().list(me().user_id), "scopes": list(auth.SCOPES),
                "may_grant_admin": me().admin}

    @api.post("/keys")
    async def keys_create(request: Request):
        """Make a key. Its value is in this answer and nowhere else, ever."""
        body = await request.json()
        if not isinstance(body, dict):
            raise fail(400, "send a JSON object with name and scopes")
        try:
            record, value = await key_store().create(me().user_id, body.get("name"), body.get("scopes"),
                                                     admin=me().admin)
        except auth.AuthError as exc:
            raise fail(403 if "only an admin" in str(exc) else 400, str(exc)) from exc
        audit.add(me().user_id, "API key created", {"key": record["id"], "name": record["name"],
                                                    "scopes": record["scopes"]})
        return {"key": record, "value": value}

    @api.delete("/keys/{key_id}")
    async def keys_revoke(key_id: str):
        if not await key_store().revoke(me().user_id, key_id):
            raise fail(404, f"no active key {key_id!r}")
        audit.add(me().user_id, "API key revoked", {"key": key_id})
        return {"ok": True}

    @api.get("/costs/keys")
    async def costs_by_key():
        """What this user's runs cost, by the API key that started them."""
        store = key_store()
        return {"keys": await costview.by_key(runtime.threads.db, me().user_id, await store.list(me().user_id),
                                              await store.threads_by_key())}

    @api.get("/costs/users")
    async def costs_by_user():
        """What every user's runs cost. For an admin."""
        if not me().allows("admin"):
            raise fail(403, "this needs an admin user", guard="scope", scope="admin")
        return {"users": await costview.by_user(runtime.threads.db)}

    # --- the schema ----------------------------------------------------------

    @api.get("/openapi.json", include_in_schema=False)
    async def openapi_schema():
        return JSONResponse(build_openapi(app))

    app.include_router(api, prefix="/api/v1")
    app.include_router(api, prefix="/api", include_in_schema=False)
    app.state.api = api  # the routes themselves, for whoever needs to list them

    # --- the built UI ------------------------------------------------------

    @app.get("/{path:path}", include_in_schema=False)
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
