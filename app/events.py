"""The event stream (`architecture.md` A4).

Every node transition, tool call, approval request and model call is emitted
as a typed event with an ID that increases per thread. Events are persisted,
and every consumer (CLI now, UI and API later) reads this one stream.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

import aiosqlite

EventType = Literal[
    "run_start",
    "node",
    "model_call",
    "tool_call",
    "tool_result",
    "approval_request",
    "approval_decision",
    "taint",
    "snapshot",
    "rewind",
    "fork",
    "run_end",
    "control",
    "model_error",
    "monitor",
    "ask_human",
    "human_answer",
    "refusal",
    "reroute",
    "coverage",
    # Research (`phase-07.md`).
    "branch_start",
    "branch_end",
    "search",
    "source",
    "verify",
    "round",
    "report",
    # Memory, lessons, handoffs and writing (`phase-08.md`).
    "recall",
    "handoff",
    "memory",
    "lesson",
    "outline",
    "draft",
    "critique",
    "saved",
    # Model mixes (`phase-09.md`).
    "backoff",
    "rotation",
    "escalation",
    # Summarisation of older turns (`phase-12.md`).
    "compaction",
    "blocked",
    "critic",
    # Per-run metacognition extras (`metacognition.md` G7).
    "expectation",
    "ledger",
    "retrospective",
    # A follow-up: a new prompt on a thread that has ended.
    "turn",
    # Transient (never persisted, id 0): live model output.
    "model_start",
    "model_delta",
    "shell_start",
    "shell_output",
]


@dataclass(frozen=True)
class Event:
    thread_id: str
    id: int
    type: EventType
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = 0.0


Subscriber = Callable[[Event], Awaitable[None] | None]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    thread_id TEXT NOT NULL,
    id        INTEGER NOT NULL,
    ts        REAL NOT NULL,
    type      TEXT NOT NULL,
    data      TEXT NOT NULL,
    dedup_key TEXT,
    PRIMARY KEY (thread_id, id)
);
CREATE UNIQUE INDEX IF NOT EXISTS events_dedup
    ON events (thread_id, dedup_key) WHERE dedup_key IS NOT NULL;
-- What each model call sent and received (A4). Secrets are removed before a
-- row is written; see app/redact.py.
CREATE TABLE IF NOT EXISTS payloads (
    thread_id TEXT NOT NULL,
    call      TEXT NOT NULL,
    ts        REAL NOT NULL,
    duration  REAL,
    request   TEXT NOT NULL,
    response  TEXT,
    error     TEXT,
    PRIMARY KEY (thread_id, call)
);
"""


class EventBus:
    """Persists events to SQLite and fans them out to subscribers."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db: aiosqlite.Connection | None = None
        self._subscribers: list[Subscriber] = []
        self._live: list[Subscriber] = []  # also receive transient events
        # Tools can run concurrently; IDs and delivery order must not interleave.
        self._lock = asyncio.Lock()

    async def open(self) -> "EventBus":
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._db_path)
        await self._db.executescript(_SCHEMA)
        await self._db.commit()
        return self

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def __aenter__(self) -> "EventBus":
        return await self.open()

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    def subscribe(self, subscriber: Subscriber, *, transient: bool = False) -> None:
        """Receive persisted events; with `transient`, live deltas as well."""
        (self._live if transient else self._subscribers).append(subscriber)

    def unsubscribe(self, subscriber: Subscriber) -> None:
        for group in (self._subscribers, self._live):
            if subscriber in group:
                group.remove(subscriber)

    async def publish(self, thread_id: str, type: EventType, data: dict[str, Any]) -> None:
        """Send a transient event to live subscribers. It is not stored."""
        event = Event(thread_id=thread_id, id=0, type=type, data=data, ts=time.time())
        for subscriber in list(self._live):
            result = subscriber(event)
            if result is not None:
                await result

    async def emit(
        self,
        thread_id: str,
        type: EventType,
        data: dict[str, Any] | None = None,
        *,
        dedup_key: str | None = None,
    ) -> Event | None:
        """Persist and publish one event.

        With `dedup_key`, an event that was already emitted for this thread
        under the same key is skipped and `None` is returned. A node that
        LangGraph re-executes after an interrupt uses this so it does not
        report the same thing twice.
        """
        async with self._lock:
            return await self._emit(thread_id, type, data, dedup_key)

    async def _emit(
        self, thread_id: str, type: EventType, data: dict[str, Any] | None, dedup_key: str | None
    ) -> Event | None:
        assert self._db is not None, "EventBus is not open"
        if dedup_key is not None:
            cur = await self._db.execute(
                "SELECT 1 FROM events WHERE thread_id = ? AND dedup_key = ?",
                (thread_id, dedup_key),
            )
            if await cur.fetchone():
                return None
        cur = await self._db.execute(
            "SELECT COALESCE(MAX(id), 0) + 1 FROM events WHERE thread_id = ?", (thread_id,)
        )
        (next_id,) = await cur.fetchone()
        event = Event(thread_id=thread_id, id=next_id, type=type, data=data or {}, ts=time.time())
        await self._db.execute(
            "INSERT INTO events (thread_id, id, ts, type, data, dedup_key) VALUES (?, ?, ?, ?, ?, ?)",
            (thread_id, event.id, event.ts, event.type, json.dumps(event.data), dedup_key),
        )
        await self._db.commit()
        for subscriber in [*self._subscribers, *self._live]:
            result = subscriber(event)
            if result is not None:
                await result
        return event

    async def save_payload(
        self, thread_id: str, call: str, *, request: Any, response: Any = None,
        error: str | None = None, duration: float | None = None,
    ) -> None:
        """Store what one model call sent and received. The caller has scrubbed it."""
        assert self._db is not None, "EventBus is not open"
        async with self._lock:
            await self._db.execute(
                "INSERT OR REPLACE INTO payloads VALUES (?, ?, ?, ?, ?, ?, ?)",
                (thread_id, call, time.time(), duration, json.dumps(request),
                 json.dumps(response) if response is not None else None, error),
            )
            await self._db.commit()

    async def payload(self, thread_id: str, call: str) -> dict[str, Any] | None:
        assert self._db is not None, "EventBus is not open"
        cur = await self._db.execute(
            "SELECT ts, duration, request, response, error FROM payloads WHERE thread_id = ? AND call = ?",
            (thread_id, call),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        return {"call": call, "ts": row[0], "duration": row[1], "request": json.loads(row[2]),
                "response": json.loads(row[3]) if row[3] else None, "error": row[4]}

    async def refusal_counts(self) -> list[dict[str, Any]]:
        """Refusals per model and role, over every model call on record."""
        assert self._db is not None, "EventBus is not open"
        cur = await self._db.execute("SELECT data FROM events WHERE type = 'model_call'")
        rows: dict[tuple[str, str, str], dict[str, Any]] = {}
        for (raw,) in await cur.fetchall():
            data = json.loads(raw)
            verdict = (data.get("refusal") or {}).get("verdict")
            if verdict is None:
                continue  # not classified: an older call, or the judge's own
            key = (str(data.get("model")), str(data.get("host")), str(data.get("role")))
            row = rows.setdefault(key, {"model": key[0], "host": key[1], "role": key[2],
                                        "calls": 0, "none": 0, "soft": 0, "hard": 0})
            row["calls"] += 1
            row[verdict] = row.get(verdict, 0) + 1
        return sorted(rows.values(), key=lambda r: (r["model"], r["role"]))

    async def history(self, thread_id: str, after_id: int = 0) -> list[Event]:
        assert self._db is not None, "EventBus is not open"
        cur = await self._db.execute(
            "SELECT id, ts, type, data FROM events WHERE thread_id = ? AND id > ? ORDER BY id",
            (thread_id, after_id),
        )
        return [
            Event(thread_id=thread_id, id=row[0], ts=row[1], type=row[2], data=json.loads(row[3]))
            for row in await cur.fetchall()
        ]


# --- CLI rendering ---------------------------------------------------------


def format_cost(cost: dict[str, Any]) -> str:
    """Render a cost summary without ever showing an unknown cost as $0."""
    unknown = cost.get("unknown_calls", 0)
    priced = cost.get("priced_calls", 0)
    local = cost.get("local_calls", 0)
    usd = cost.get("usd", 0.0)
    if unknown:
        note = f"{unknown} call(s) with price not set"
        if not priced:
            return f"unknown ({note})"
        return f"at least ${usd:.4f} ({note})"
    if priced:
        return f"${usd:.4f}"
    if local:
        return "local, no charge"
    return "no charge"


def format_refused(cost: dict[str, Any]) -> str:
    """The part of a total that went on replies set aside as refusals, or ''."""
    refused = cost.get("refused") or {}
    if not refused.get("calls"):
        return ""
    if refused.get("unknown_calls"):
        amount = "price not set"
    elif refused.get("priced_calls"):
        amount = f"${refused.get('usd', 0.0):.4f}"
    else:
        amount = "local, no charge"
    return f"includes {refused['calls']} refused call(s): {amount}"


def format_call_cost(data: dict[str, Any]) -> str:
    state = data.get("cost_state")
    if state == "priced":
        return f"${data.get('cost_usd', 0.0):.4f}"
    if state == "local":
        return "local, no charge"
    return "price not set"


def format_event(event: Event) -> str:
    d = event.data
    match event.type:
        case "run_start":
            return (f"[run] start thread={event.thread_id} mode={d.get('mode')} safety={d.get('safety')}"
                    + (f" mix={d.get('mix')}" if d.get("mix") else "")
                    + (" metacognition=" + (",".join(k for k, on in d["metacognition"].items() if on) or "none")
                       if d.get("metacognition") else ""))
        case "node":
            return f"[node] {d.get('name')}"
        case "model_call":
            return (
                f"[model] {d.get('role')} model={d.get('model')} host={d.get('host')} "
                f"tokens in={d.get('tokens_in')} out={d.get('tokens_out')} cost={format_call_cost(d)}"
            )
        case "tool_call":
            return f"[tool] {d.get('tool')} {json.dumps(d.get('args'), ensure_ascii=False)}"
        case "tool_result":
            if "exit_code" in d:
                extra = f"; full output in {d['log']}" if d.get("log") else ""
                net = " (network)" if d.get("network") else ""
                return f"[tool] {d.get('tool')}{net} -> exit code {d['exit_code']}, {d.get('chars')} chars{extra}"
            if d.get("summary"):
                return f"[tool] {d.get('tool')} -> {d['summary']}"
            extra = " (truncated; full output in " + d["log"] + ")" if d.get("log") else ""
            return f"[tool] {d.get('tool')} -> {d.get('chars')} chars{extra}"
        case "approval_request":
            return (
                f"[approval] {d.get('tool')} needs approval "
                f"(reason: {d.get('reason')}) {json.dumps(d.get('args'), ensure_ascii=False)}"
            )
        case "approval_decision":
            return f"[approval] {d.get('tool')} {d.get('decision')}"
        case "monitor":
            found = "; ".join(d.get("findings") or [])
            return f"[monitor] {d.get('decision')}" + (f": {found}" if found else "")
        case "ask_human":
            return f"[question] {d.get('question')}"
        case "human_answer":
            return f"[question] {d.get('decision')}" + (f": {d.get('answer')}" if d.get("answer") else "")
        case "refusal":
            aside = " (reply set aside)" if d.get("discarded") else ""
            return f"[refusal] {d.get('verdict')} from {d.get('role')} model={d.get('model')}{aside}: {d.get('reason')}"
        case "reroute":
            return (f"[reroute] {d.get('role')}: {d.get('from_model')} -> {d.get('to_model')} "
                    f"({d.get('reroutes')} of {d.get('max_reroutes')})")
        case "backoff":
            return (f"[backoff] {d.get('role')} model={d.get('model')} answered {d.get('status')}: "
                    f"waiting {d.get('wait')}s (retry {d.get('attempt')} of {d.get('retries')})")
        case "rotation":
            return (f"[rotation] {d.get('role')}: {d.get('from_model')} -> {d.get('to_model')} "
                    f"({d.get('reason')})")
        case "compaction":
            if d.get("compacted"):
                return (f"[summary] {d.get('role')}: {d.get('summarised_messages')} older messages summarised, "
                        f"{d.get('tokens_before')} -> {d.get('tokens_after')} tokens "
                        f"(past 70% of {d.get('window')}); the first message is unchanged")
            return f"[summary] {d.get('role')}: older turns were not summarised: {d.get('reason')}"
        case "escalation":
            return (f"[escalation] {d.get('role')}: {d.get('from_model')} -> {d.get('to_model')} "
                    f"({d.get('escalations')} of {d.get('max_escalations')})")
        case "blocked":
            return f"[blocked] {d.get('role')} model={d.get('model')}: {d.get('reason')}"
        case "critic":
            tools = ", ".join(call.get("tool", "") for call in d.get("calls") or [])
            return f"[critic] {d.get('verdict')} on {tools}" + (f": {d.get('reason')}" if d.get("reason") else "")
        case "coverage":
            did = "sent back to the planner" if d.get("action") == "sent_back" else "added as steps"
            return f"[coverage] the plan left out: {'; '.join(d.get('missing') or [])} ({did})"
        case "branch_start":
            return f"[branch] {d.get('id')} started: {d.get('question')}"
        case "branch_end":
            return (f"[branch] {d.get('id')} {d.get('status')}: {d.get('claims')} claim(s), "
                    f"{d.get('sources')} source(s), cost={format_cost(d.get('cost') or {})}")
        case "search":
            where = d.get("engine") or "web"
            return f"[search] {d.get('branch')} {where}: {d.get('query')!r} -> {d.get('results')} ({d.get('cache')})"
        case "source":
            state = "read" if d.get("ok") else f"failed: {d.get('error')}"
            return f"[source] {d.get('branch')} {d.get('url')} ({d.get('cache')}, {state})"
        case "verify":
            return f"[verify] {d.get('verified')} of {d.get('total')} claim(s) found at their source; {d.get('dropped')} dropped"
        case "round":
            return f"[round] {d.get('round')}: still open: {'; '.join(d.get('questions') or [])}"
        case "report":
            gaps = d.get("gaps") or []
            return (f"[report] {', '.join(d.get('files') or [])}: {d.get('claims')} claim(s), {d.get('dropped')} dropped, "
                    f"{d.get('sources')} source(s) read, {d.get('uncited')} not cited, "
                    + (f"open gaps: {'; '.join(gaps)}" if gaps else "no open gaps"))
        case "recall":
            memories, lessons = d.get("memories") or [], d.get("lessons") or []
            tainted = sum(1 for m in memories if m.get("tainted"))
            text = (f"[recall] {len(memories)} memory(ies)" + (f" ({tainted} tainted)" if tainted else "")
                    + f", {len(lessons)} lesson(s), {d.get('method')} match")
            if d.get("reembedded"):
                text += f"; {d['reembedded']} re-embedded for the current embedding model"
            if d.get("note"):
                text += f"; {d['note']}"
            return text
        case "handoff":
            return (f"[handoff] brief from thread {d.get('from_thread')}: {d.get('claims')} claim(s), "
                    f"{d.get('gaps')} gap(s); untrusted")
        case "memory":
            tainted = " (tainted)" if d.get("tainted") else ""
            return f"[memory] {d.get('action')} {d.get('id')}{tainted}" + (f": {d.get('text')}" if d.get("text") else "")
        case "expectation":
            if d.get("phase") == "expect":
                return f"[expect] {', '.join(d.get('tools') or [])}: {d.get('expect') or 'not stated'}"
            return (f"[outcome] {d.get('outcome') or 'not stated'}"
                    + (f": {d.get('why')}" if d.get("why") else ""))
        case "ledger":
            return "[ledger] " + "; ".join(
                f"{e.get('id')} {e.get('status')}" for e in d.get("entries") or [])
        case "retrospective":
            return f"[retrospective] {d.get('text')}"
        case "turn":
            return f"[follow-up {d.get('turn')}] {d.get('task')}"
        case "lesson":
            if d.get("rejected"):
                return f"[lesson] rejected: {d.get('text')} ({d.get('reason')})"
            return f"[lesson] {d.get('id')}: {d.get('text')}"
        case "outline":
            return "[outline] " + "; ".join(d.get("points") or [])
        case "draft":
            why = d.get("reason") + (f": {d.get('note')}" if d.get("note") else "")
            return f"[draft] {d.get('file')} by {d.get('author')}: {d.get('words')} words ({why})"
        case "critique":
            failed = [c["detail"] for c in d.get("checks") or [] if not c.get("ok")]
            listed = "; ".join([*failed, *(d.get("issues") or [])])
            text = f"[critique] v{d.get('of')}: {d.get('verdict')}" + (f": {listed}" if listed else "")
            if d.get("note"):
                text += f" ({d['note']})"
            if d.get("guard"):
                text += f" [revision limit {d.get('max_revisions')} reached: not revised again]"
            return text
        case "saved":
            return (f"[saved] {d.get('file')}: {d.get('words')} words, style {d.get('style')}"
                    + (f"; {len(d['open_issues'])} issue(s) open" if d.get("open_issues") else ""))
        case "snapshot":
            return f"[snapshot] {str(d.get('sha'))[:12]} after {d.get('node')}"
        case "rewind":
            return f"[rewind] to checkpoint {d.get('checkpoint_id')} (files at {str(d.get('sha'))[:12]})"
        case "fork":
            return (f"[fork] from thread {d.get('parent')} checkpoint {d.get('checkpoint_id')}"
                    + (f" onto mix {d.get('mix')}" if d.get("mix") else ""))
        case "model_error":
            return f"[model] {d.get('role')} model={d.get('model')} failed: {d.get('error')}"
        case "control":
            return f"[control] {d.get('action')}" + (f" {d.get('detail')}" if d.get("detail") else "")
        case "taint":
            return f"[taint] thread is now tainted by {d.get('kind')}: {d.get('ref')}"
        case "run_end":
            cost = d.get("cost", {})
            refused = format_refused(cost)
            return (
                f"[total] status={d.get('status')} steps={d.get('steps')} "
                f"tokens in={cost.get('tokens_in', 0)} out={cost.get('tokens_out', 0)} "
                f"cost={format_cost(cost)}" + (f" ({refused})" if refused else "")
            )
    return f"[{event.type}] {json.dumps(d, ensure_ascii=False)}"


def cli_printer(write: Callable[[str], None] = print) -> Subscriber:
    def _print(event: Event) -> None:
        write(format_event(event))

    return _print
