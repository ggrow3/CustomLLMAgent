"""Driving a run, and run control (`architecture.md` A14).

There is one way to run a thread, `run_thread`, and one way to stop it:
cancel the task that is running it. The CLI (Ctrl+C) and the UI both do
exactly that, so they leave the same state.

- **Stop** cancels the in-flight model call or kills the in-flight sandbox
  command. The interrupted node's work is not checkpointed; the thread stays
  at its last checkpoint, marked `stopped`, and can be resumed.
- **Pause** lets the current node finish, then parks the thread (`paused`).
- **Limits** can be lowered for a running thread, never raised.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from langgraph.types import Command

from app import metacognition as meta
from app.drafts import Drafts, word_count
from app.graphs.common import HandoffError, read_brief
from app.policy import custom_rules
from app.styles import pick_style
from app.redact import scrub_text
from app.graphs.coding import RUN_MIXES, Runtime, validate_decisions
from app.snapshots import snapshot as take_snapshot
from app.telemetry import run_span
from app.state import follow_up_state, initial_state
from app.workspace import validate_id

# An approver receives the pending calls and returns a decision per call, or
# None to leave the run paused.
Approver = Callable[[list[dict[str, Any]]], Awaitable[dict[str, dict[str, Any]] | None]]

STOPPED = "stopped"
PAUSED = "paused"
TIGHTENABLE = ("max_steps", "max_tool_retries", "max_cost_usd", "max_replans", "max_reroutes")


class UsageError(Exception):
    """The request cannot be carried out as given."""


class LimitRaised(Exception):
    """A request tried to raise a limit; limits can only be lowered here."""

    def __init__(self, name: str, current: Any, asked: Any) -> None:
        super().__init__(
            f"{name} can only be lowered for a running thread (it is {current}, {asked} was asked); "
            "raising it needs the command line or .env and a new run"
        )
        self.name = name


def thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def pending_calls(snapshot: Any) -> list[dict[str, Any]] | None:
    """The calls a paused thread is waiting on a human for, if any."""
    for task in snapshot.tasks:
        for pending in task.interrupts:
            return pending.value["calls"]
    return None


def effective_status(values: dict[str, Any], control: str | None, active: bool = True) -> str | None:
    """The status to report: run control overrides what the graph last wrote."""
    status = values.get("status")
    if control and status in ("running", "awaiting_approval"):
        return control
    if status == "running" and not active:
        return STOPPED  # the process that was running it is gone
    return status


async def _control(runtime: Runtime, thread_id: str, control: str | None, action: str, detail: str = "") -> None:
    await runtime.threads.set_control(thread_id, control)
    await runtime.bus.emit(thread_id, "control", {"action": action, "detail": detail})


async def tighten_limits(runtime: Runtime, thread_id: str, asked: dict[str, Any]) -> dict[str, Any]:
    """Lower limits for one thread. Any attempt to raise one is refused."""
    current = runtime.limits_for(thread_id)
    accepted: dict[str, Any] = {}
    for name, value in asked.items():
        if name not in TIGHTENABLE:
            raise UsageError(f"{name} is not a limit that can be changed here")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise UsageError(f"{name} must be a non-negative number")
        if name != "max_cost_usd":
            if value != int(value):
                raise UsageError(f"{name} must be a whole number")
            value = int(value)
        now = getattr(current, name)
        if now is not None and value > now:
            raise LimitRaised(name, now, value)
        accepted[name] = value
    if accepted:
        overrides = {**runtime.limit_overrides.get(thread_id, {}), **accepted}
        runtime.limit_overrides[thread_id] = overrides
        await runtime.threads.set_limits(thread_id, overrides)
        detail = ", ".join(f"{k}={v}" for k, v in accepted.items())
        await runtime.bus.emit(thread_id, "control", {"action": "limits lowered", "detail": detail})
    return accepted


async def _drive(
    runtime: Runtime,
    graph: Any,
    thread_id: str,
    graph_input: Any,
    snapshot: Any,
    approver: Approver | None,
    pause_requested: Callable[[], bool],
) -> Any:
    """Step the graph one node at a time until it ends, pauses or is stopped."""
    config = thread_config(thread_id)
    pending = pending_calls(snapshot) if graph_input is None else None
    in_flight = False
    try:
        while True:
            if pending is None:
                in_flight = True
                await graph.ainvoke(graph_input, config, interrupt_after="*")
                in_flight = False
                graph_input = None
                snapshot = await graph.aget_state(config)
                if not snapshot.next:
                    break
                pending = pending_calls(snapshot)
                if pending is None:
                    if pause_requested():
                        await _control(runtime, thread_id, PAUSED, "paused")
                        break
                    continue
            decisions = await approver(pending) if approver is not None else None
            if decisions is None:
                break  # stays at the gate; resume picks it up
            graph_input = Command(resume=validate_decisions(pending, decisions))
            pending = None
    except asyncio.CancelledError:
        if in_flight:
            # Stop: the node was cut short. Nothing of it was checkpointed.
            await asyncio.shield(_control(runtime, thread_id, STOPPED, "stopped"))
        raise
    return snapshot


async def _report_end(runtime: Runtime, graph: Any, thread_id: str) -> dict[str, Any]:
    snapshot = await graph.aget_state(thread_config(thread_id))
    values = dict(snapshot.values)
    info = await runtime.threads.get(thread_id)
    values["status"] = effective_status(values, info.control if info else None)
    await runtime.bus.emit(
        thread_id,
        "run_end",
        {
            "status": values.get("status"),
            "steps": values.get("step_count", 0),
            # What was really spent, which a rewind does not reduce.
            "cost": await runtime.threads.spent(thread_id),
            "tainted": bool(values.get("tainted_by_untrusted")),
        },
    )
    return values


async def run_thread(
    runtime: Runtime,
    graph: Any,
    thread_id: str,
    *,
    task: str | None = None,
    resume: bool = False,
    approver: Approver | None = None,
    workspace: Path | None = None,
    safety: str | None = None,
    content_policy: str | None = None,
    pause_requested: Callable[[], bool] = lambda: False,
    mode: str = "coding",
    style: str | None = None,
    from_thread: str | None = None,
    mix: str | None = None,
    user_id: str | None = None,
    metacognition: dict[str, bool] | None = None,
    follow_up: bool = False,
) -> dict[str, Any]:
    """Start or resume a thread and drive it until it ends or parks.

    `follow_up`: `task` is a new prompt for a thread that has ended. It runs
    in the same thread, with the files, tier, mix and switches it has.

    `metacognition`: the features a new run switches on or off, over the
    defaults of the server's level (`app.metacognition.resolve`). None: the
    defaults. A resumed thread keeps what it started with.

    `user_id`: whose thread a new one is (the server passes the signed-in
    user). None: the process's own user. A resumed thread keeps its owner.

    Returns the final state values, with the reported status.
    """
    # The mixes are resolved once for this drive of the thread. A change made
    # on the Models page meanwhile applies from the next start or resume.
    pinned = RUN_MIXES.set({})
    try:
        return await _run_thread(
            runtime, graph, thread_id, task=task, resume=resume, approver=approver, workspace=workspace,
            safety=safety, content_policy=content_policy, pause_requested=pause_requested, mode=mode,
            style=style, from_thread=from_thread, mix=mix, user_id=user_id, metacognition=metacognition,
            follow_up=follow_up)
    finally:
        RUN_MIXES.reset(pinned)


def check_follow_up(snapshot: Any, task: str | None, thread_id: str) -> str:
    """Refuse a follow-up that could not start, before anything is recorded. Returns the thread's mode."""
    values = snapshot.values
    if not values:
        raise UsageError(f"no thread {thread_id!r} to follow up")
    if snapshot.next:
        raise UsageError(f"thread {thread_id!r} has not ended (status {values.get('status')!r}); "
                         "a follow-up is sent after the run has ended")
    if not (task or "").strip():
        raise UsageError("a follow-up needs a prompt")
    return values.get("mode") or "coding"


def check_metacognition(runtime: Runtime, asked: Any) -> dict[str, bool] | None:
    """What to store for a new run: None when it asked for nothing, else all four features."""
    if asked is None:
        return None
    try:
        return meta.resolve(runtime.settings.metacognition, asked)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc


async def _run_thread(
    runtime: Runtime,
    graph: Any,
    thread_id: str,
    *,
    task: str | None,
    resume: bool,
    approver: Approver | None,
    workspace: Path | None,
    safety: str | None,
    content_policy: str | None,
    pause_requested: Callable[[], bool],
    mode: str,
    style: str | None,
    from_thread: str | None,
    mix: str | None,
    user_id: str | None = None,
    metacognition: dict[str, bool] | None = None,
    follow_up: bool = False,
) -> dict[str, Any]:
    validate_id(thread_id, "thread id")
    config = thread_config(thread_id)
    snapshot = await graph.aget_state(config)
    exists = bool(snapshot.values)

    if follow_up:
        if resume:
            raise UsageError("--follow-up sends a new prompt; --resume continues the one that is paused")
        thread_mode = check_follow_up(snapshot, task, thread_id)
        if workspace is not None:
            raise UsageError("--workspace is set when a thread starts and cannot be changed")
        asked = (task or "").strip()
        info = await runtime.threads.get(thread_id)
        runtime.load_thread(info)
        runtime.mix(runtime.mix_of(thread_id))  # the thread's mix must still pass every guard
        if runtime.mcp is not None:
            runtime.mcp.require(thread_mode)
        if info is not None and info.control:
            await _control(runtime, thread_id, None, "resumed")
        if thread_mode == "writing":
            # A Writing thread goes on by revising its draft: the prompt is the note.
            await prepare_revision(runtime, graph, thread_id, None, asked)
            snapshot = await graph.aget_state(config)
            graph_input: Any = None
            resume = True
        else:
            turn = (snapshot.values.get("turn") or 1) + 1
            # Rewind can go back to the files as they were before this prompt.
            baseline = await asyncio.to_thread(
                take_snapshot, runtime.settings.data_dir, thread_id,
                runtime.paths(thread_id).workspace, message=f"turn {turn}",
            )
            graph_input = follow_up_state(snapshot.values, asked, baseline)
            await runtime.bus.emit(thread_id, "turn", {
                "turn": turn, "task": asked,
                **({"first_round": graph_input["round_base"] + 1} if thread_mode == "research" else {})})
    elif resume:
        if not exists:
            raise UsageError(f"no thread {thread_id!r} to resume")
        if not snapshot.next:
            raise UsageError(
                f"thread {thread_id!r} has ended with status "
                f"{snapshot.values.get('status')!r}; there is nothing to resume"
            )
        if workspace is not None:
            raise UsageError("--workspace is set when a thread starts and cannot be changed")
        graph_input = None
        info = await runtime.threads.get(thread_id)
        runtime.load_thread(info)
        runtime.mix(runtime.mix_of(thread_id))  # the thread's mix must still pass every guard
        if runtime.mcp is not None:
            runtime.mcp.require(snapshot.values.get("mode") or "coding")
        if info is not None and info.control:
            await _control(runtime, thread_id, None, "resumed")
    else:
        if exists:
            raise UsageError(f"thread {thread_id!r} already exists; continue it with --resume")
        if not task:
            raise UsageError("a task is required to start a run")
        owner = user_id or runtime.settings.user_id
        check_start(runtime, mode, content_policy or runtime.settings.content_policy, style, from_thread, owner)
        if mode == "writing":
            style = pick_style(runtime.settings.styles_file, style).name
        mix = mix or runtime.settings.mix
        runtime.mix(mix)  # ConfigError before anything is recorded
        features = check_metacognition(runtime, metacognition)
        if runtime.mcp is not None:
            runtime.mcp.require(mode)  # an MCP server the mode needs must be up
        info = await runtime.threads.register(
            thread_id,
            owner,
            workspace=workspace,
            safety=safety or runtime.settings.safety,
            content_policy=content_policy or runtime.settings.content_policy,
            task=task,
            mode=mode,
            style=style,
            from_thread=from_thread,
            mix=mix,
            metacognition=features,
        )
        runtime.load_thread(info)
        # The starting point for rewind: the files as they are before the run.
        baseline = await asyncio.to_thread(
            take_snapshot, runtime.settings.data_dir, thread_id,
            runtime.paths(thread_id).workspace, message="start",
        )
        graph_input = initial_state(task, mode=mode, snapshot_sha=baseline, style=style, from_thread=from_thread,
                                    mix=mix)

    runtime.paths(thread_id)
    with run_span(thread_id, mode=runtime.thread_modes.get(thread_id, "coding"), resumed=resume,
                  mix=runtime.mix_of(thread_id), user_id=runtime.user_of(thread_id)) as trace_id:
        return await _run_traced(runtime, graph, thread_id, graph_input, snapshot, approver, pause_requested,
                                 resume, info, trace_id)


async def _run_traced(runtime: Runtime, graph: Any, thread_id: str, graph_input: Any, snapshot: Any,
                      approver: Any, pause_requested: Any, resume: bool, info: Any,
                      trace_id: str | None) -> Any:
    """Drive the graph to its next stop. `trace_id` is this run's trace, when telemetry is on."""
    await runtime.bus.emit(
        thread_id,
        "run_start",
        {"mode": runtime.thread_modes.get(thread_id, "coding"), "safety": runtime.safety_for(thread_id),
         "resumed": resume,
         **({"trace_id": trace_id} if trace_id else {}),
         **({"style": info.style} if info is not None and info.style else {}),
         **({"mix": runtime.mix_of(thread_id)} if runtime.mix_of(thread_id) else {}),
         # Only for a run that chose its own features; otherwise the level says it all.
         **({"metacognition": runtime.meta_for(thread_id)} if thread_id in runtime.thread_meta else {}),
         **({"from_thread": info.from_thread} if info is not None and info.from_thread else {}),
         **({"content_policy": runtime.policy_for(thread_id)} if runtime.policy_for(thread_id) != "open" else {}),
         **({"web": "off"} if runtime.web is not None and runtime.web.no_web else {})},
    )
    try:
        await _drive(runtime, graph, thread_id, graph_input, snapshot, approver, pause_requested)
    except asyncio.CancelledError:
        await asyncio.shield(_report_end(runtime, graph, thread_id))
        raise
    return await _report_end(runtime, graph, thread_id)


def check_start(runtime: Runtime, mode: str, content_policy: str, style: str | None,
                from_thread: str | None, user_id: str | None = None) -> None:
    """Refuse a run that could not start, before anything is recorded."""
    if content_policy == "custom":
        custom_rules()  # ConfigError when policy.yaml is missing or malformed
    if style and mode != "writing":
        raise UsageError("--style applies to --mode writing")
    if mode == "writing":
        pick_style(runtime.settings.styles_file, style)
    if from_thread:
        if mode not in ("writing", "coding"):
            raise UsageError("--from-thread applies to --mode writing and --mode coding")
        try:
            # Only a brief of the same user's own thread can be handed over.
            read_brief(runtime.settings.data_dir, user_id or runtime.settings.user_id, from_thread)
        except HandoffError as exc:
            raise UsageError(str(exc)) from exc


async def prepare_revision(runtime: Runtime, graph: Any, thread_id: str, content: str | None,
                           note: str | None) -> dict[str, Any]:
    """Put the user's own edit and note into a finished Writing thread (`phase-08.md`).

    The edit is saved as the next version, written by the user. Both go to
    the next revision as user input: they are trusted and do not taint the
    thread. The thread is left ready to resume at CritiqueAndEdit.
    """
    note = (note or "").strip() or None
    config = thread_config(thread_id)
    snapshot = await graph.aget_state(config)
    values = snapshot.values
    if not values or values.get("mode") != "writing":
        raise UsageError("only a Writing thread has a draft to revise")
    if snapshot.next:
        raise UsageError("the thread has not finished; a draft is revised after the run has saved it")
    versions = list(values.get("drafts") or [])
    if not versions:
        raise UsageError("the thread has no draft yet")
    drafts = Drafts(runtime.paths(thread_id).drafts)
    current = await asyncio.to_thread(drafts.read, versions[-1]["version"])
    edited = content is not None and content.strip() != current.strip()
    if not edited and not note:
        raise UsageError("nothing to revise: change the draft or add a note")
    update: dict[str, Any] = {"status": "running", "result": "", "needs_critique": False,
                              "user_input": {"edited": edited, "note": note}}
    if edited:
        text = content.strip() + "\n"  # type: ignore[union-attr]
        number = len(versions) + 1
        await asyncio.to_thread(drafts.write, number, text)
        entry = {"version": number, "file": drafts.name(number), "words": word_count(text), "at": time.time(),
                 "author": "user", "reason": "user edit", "revises": versions[-1]["version"]}
        await runtime.bus.emit(thread_id, "draft", entry)
        update["drafts"] = [*versions, entry]
    # As if the Draft node had just run: the next node is CritiqueAndEdit.
    await graph.aupdate_state(config, update, as_node="Draft")
    return update["user_input"]


class RunManager:
    """Runs threads as background tasks for the server."""

    def __init__(self, runtime: Runtime, graph: Any) -> None:
        self.runtime, self.graph = runtime, graph
        self.tasks: dict[str, asyncio.Task[Any]] = {}
        self._pause: set[str] = set()
        self._waiting: dict[str, asyncio.Future[Any]] = {}
        self._calls: dict[str, list[dict[str, Any]]] = {}
        self.errors: dict[str, str] = {}

    def active(self, thread_id: str) -> bool:
        task = self.tasks.get(thread_id)
        return task is not None and not task.done()

    def _approver(self, thread_id: str, first: dict[str, Any] | None = None) -> Approver:
        preset = [first] if first is not None else []

        async def approve(calls: list[dict[str, Any]]) -> dict[str, Any] | None:
            if preset:
                return preset.pop()
            future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
            self._waiting[thread_id], self._calls[thread_id] = future, calls
            try:
                return await future
            finally:
                self._waiting.pop(thread_id, None)
                self._calls.pop(thread_id, None)

        return approve

    def _spawn(self, thread_id: str, **kwargs: Any) -> None:
        async def body() -> None:
            self._pause.discard(thread_id)
            self.errors.pop(thread_id, None)
            try:
                await run_thread(
                    self.runtime, self.graph, thread_id,
                    pause_requested=lambda: thread_id in self._pause, **kwargs,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - reported to the UI, never lost
                # A provider's error can echo the request back, key included.
                self.errors[thread_id] = scrub_text(
                    f"{type(exc).__name__}: {exc}", [endpoint.api_key for endpoint, _ in
                                                    self.runtime.ladder(None, self.runtime.mix_of(thread_id))])
                await self.runtime.bus.emit(
                    thread_id, "run_end",
                    {"status": "failed", "error": self.errors[thread_id], "steps": 0,
                     "cost": await self.runtime.threads.spent(thread_id)},
                )

        self.tasks[thread_id] = asyncio.create_task(body(), name=f"run-{thread_id}")

    async def start(self, thread_id: str, task: str, *, safety: str, content_policy: str,
                    mode: str = "coding", style: str | None = None, from_thread: str | None = None,
                    mix: str | None = None, user_id: str | None = None,
                    metacognition: dict[str, bool] | None = None) -> None:
        if (await self.graph.aget_state(thread_config(thread_id))).values:
            raise UsageError(f"thread {thread_id!r} already exists")
        check_start(self.runtime, mode, content_policy, style, from_thread, user_id)
        check_metacognition(self.runtime, metacognition)  # refused here, before a task exists
        if mix is not None:
            self.runtime.mix(mix)  # ConfigError here, before a task exists, when a guard refuses the mix
        self._spawn(thread_id, task=task, safety=safety, content_policy=content_policy, mode=mode,
                    style=style, from_thread=from_thread, mix=mix, user_id=user_id,
                    metacognition=metacognition, approver=self._approver(thread_id))

    async def follow_up(self, thread_id: str, task: str) -> None:
        """Send a new prompt to a thread that has ended. It runs in the same thread."""
        if self.active(thread_id):
            raise UsageError("the thread is still running; a follow-up is sent after it has ended")
        mode = check_follow_up(await self.graph.aget_state(thread_config(thread_id)), task, thread_id)
        if mode == "writing":
            await self.revise(thread_id, None, task)  # refused here when there is nothing to revise
            return
        self._spawn(thread_id, task=task, follow_up=True, approver=self._approver(thread_id))

    async def revise(self, thread_id: str, content: str | None, note: str | None) -> None:
        """Start the next revision of a Writing thread from the user's edit and note."""
        if self.active(thread_id):
            raise UsageError("the thread is already running")
        await prepare_revision(self.runtime, self.graph, thread_id, content, note)
        self._spawn(thread_id, resume=True, approver=self._approver(thread_id))

    async def resume(self, thread_id: str) -> None:
        if self.active(thread_id):
            raise UsageError("the thread is already running")
        snapshot = await self.graph.aget_state(thread_config(thread_id))
        if not snapshot.values or not snapshot.next:
            raise UsageError("there is nothing to resume")
        self._spawn(thread_id, resume=True, approver=self._approver(thread_id))

    async def approve(self, thread_id: str, decisions: dict[str, Any]) -> None:
        """Answer the pending approval. This is the same resume path the CLI uses."""
        waiting = self._waiting.get(thread_id)
        if waiting is None and self.active(thread_id):
            # The run may have reached its gate a moment before its task parked there. A
            # program answers faster than a person: give the task that moment.
            for _ in range(150):
                snapshot = await self.graph.aget_state(thread_config(thread_id))
                if pending_calls(snapshot) is None and snapshot.values.get("status") != "awaiting_approval":
                    break  # it is simply running
                await asyncio.sleep(0.02)
                waiting = self._waiting.get(thread_id)
                if waiting is not None or not self.active(thread_id):
                    break
        if waiting is not None and not waiting.done():
            validate_decisions(self._calls[thread_id], decisions)
            waiting.set_result(decisions)
            return
        if self.active(thread_id):
            raise UsageError("the thread is not waiting for approval")
        # Parked at the gate with no task (for example after a server restart).
        snapshot = await self.graph.aget_state(thread_config(thread_id))
        calls = pending_calls(snapshot)
        if calls is None:
            raise UsageError("the thread is not waiting for approval")
        validate_decisions(calls, decisions)
        self._spawn(thread_id, resume=True, approver=self._approver(thread_id, decisions))

    def pause(self, thread_id: str) -> None:
        if not self.active(thread_id):
            raise UsageError("the thread is not running")
        self._pause.add(thread_id)

    async def stop(self, thread_id: str) -> None:
        task = self.tasks.get(thread_id)
        if task is None or task.done():
            raise UsageError("the thread is not running")
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def close(self) -> None:
        for task in list(self.tasks.values()):
            task.cancel()
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)
