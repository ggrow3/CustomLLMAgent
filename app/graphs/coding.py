"""The Coding graph (`architecture.md` A1, A3).

    RecallMemory -> Plan -> Execute <-> ApprovalGate -> TestAndVerify -> Reflect

LangGraph owns the state, the checkpoints and the pause. PydanticAI owns each
model call. A write tool is never run by the model's say-so: the Execute node
stores the proposed call, the ApprovalGate node pauses for a human decision,
and Execute then runs the stored call before it makes any further model call.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic_ai import (
    DeferredToolRequests,
    DeferredToolResults,
    OutputRetriesExceeded,
    Tool,
    ToolApproved,
    ToolDenied,
    ToolRetriesExceeded,
    capture_run_messages,
)
from pydantic_ai.models import Model

from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, ToolReturnPart

from app import coverage, refusal
from app import metacognition as meta
from app.agents.coding import (
    Assessed,
    build_executor,
    build_planner,
    executor_prompt,
    parse_assessed_plan,
    parse_plan,
    parse_report,
)
from app.agents.reflection import build_risk_critic
from app.config import Endpoint, Limits, Settings
from app.costs import CostCapExceeded, CostUnknown
from app.events import EventBus
from app.graphs.common import HandoffError, RateLimited, model_calls
from app.policy import system_prompt
from app.tools.memory import memory_tools
from app.llm_factory import Budget, ContextFull, GuardedModel, model_judge, stream_handler, tool_output_limit
from app.safety import StepLimitExceeded, decide
from app.sandbox import Sandbox
from app.snapshots import snapshot, tree_of
from app.telemetry import note_tool_retry, traced
from app.state import (
    AgentState,
    empty_cost,
    sum_cost,
    check_history_schema,
    history_revision,
    pack_history,
    unpack_history,
)
from app.tools.files import ToolDeps, finish_output, tool_kind
from app.tools.shell import shell_tools
from app.workspace import ThreadPaths

# Statuses a run can end or pause with.
RUNNING = "running"
AWAITING_APPROVAL = "awaiting_approval"
DONE = "done"
STOP_STATUSES = {
    StepLimitExceeded: "max_steps",
    ToolRetriesExceeded: "max_tool_retries",
    OutputRetriesExceeded: "max_tool_retries",
    CostCapExceeded: "cost_cap",
    CostUnknown: "cost_unknown",
    ContextFull: "context_full",
}

# The mixes one drive of a thread has resolved. A run that is under way keeps
# the models it started with when the Models page changes the file (`ui.md` U14).
RUN_MIXES: ContextVar[dict[str, Any] | None] = ContextVar("run_mixes", default=None)

DECISIONS = ("approve", "reject", "edit")
QUESTION_DECISIONS = ("answer", "stop")
# A question about a refused reply can also be closed by taking the reply as it is.
REFUSAL_DECISIONS = (*QUESTION_DECISIONS, "accept")


@dataclass
class Runtime:
    """Everything the graph's nodes need that is not graph state."""

    settings: Settings
    model: Model | None  # the endpoint from .env; None when a mix supplies the models
    bus: EventBus
    # Extra executor tools. Used by tests (for example a tool that returns
    # untrusted content); later phases add their tools through the registry.
    extra_tools: Sequence[Tool[ToolDeps]] = ()
    extra_tool_kinds: dict[str, str] = field(default_factory=dict)
    sandbox: Sandbox | None = None
    saver: Any = None  # the checkpointer
    threads: Any = None  # app.threads.ThreadStore
    # Per-thread choices, loaded from the thread registry when a run starts.
    thread_safety: dict[str, str] = field(default_factory=dict)
    # Whose thread each one is (Phase 13). A thread not seen yet belongs to the process's own user.
    owners: dict[str, str] = field(default_factory=dict)
    thread_policy: dict[str, str] = field(default_factory=dict)
    thread_mix: dict[str, str | None] = field(default_factory=dict)
    # The metacognition features a thread chose; absent: the level's defaults.
    thread_meta: dict[str, dict[str, bool]] = field(default_factory=dict)
    limit_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Threads bound to an existing directory with --workspace: id -> path.
    bindings: dict[str, Path] = field(default_factory=dict)
    # The models for settings.ladder, in the same order (`models-and-content.md` M5).
    ladder_models: Sequence[Model] = ()
    # The optional local judge for weakened prose. None: weakening is not checked.
    judge_model: Model | None = None
    # The web client Research uses (app.tools.web.Web). None: no research.
    web: Any = None
    # Budgets of research branches running in parallel, per (thread, epoch, round).
    peers: dict[Any, list[Any]] = field(default_factory=dict)
    # Each thread's mode, as far as this process has seen it.
    thread_modes: dict[str, str] = field(default_factory=dict)
    # Long-term memory and lessons (app.memory.MemoryStore). None: nothing is recalled or saved.
    memory: Any = None
    # --- model mixes (Phase 9) ---
    # Models handed in by name (tests): they are used instead of building one from mixes.yaml.
    models: dict[str, Model] = field(default_factory=dict)
    given_model: bool = False
    # The transport under the guard, for every model built here (tests: a fake endpoint).
    transport: Any = None
    # Confidence and outcome per model (app.calibration.Calibration). None: not stored.
    calibration: Any = None
    # Waits out a rate limit. Tests replace it.
    sleep: Any = None
    # The MCP servers of config/mcp.json (app.mcp.McpHub). None: no MCP tools.
    mcp: Any = None
    _mixes: dict[str, Any] = field(default_factory=dict, repr=False)
    _built: dict[Any, Model] = field(default_factory=dict, repr=False)
    _clients: dict[Any, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.sandbox is None:
            self.sandbox = Sandbox(self.settings.sandbox_image, self.settings.shell_timeout)

    def mix(self, name: str | None = None) -> Any:
        """The resolved mix (app.mixes.ActiveMix), or None when the endpoint from .env is used.

        A mix is resolved when it is first needed, and only then are its keys read.
        """
        name = name or self.settings.mix
        if name is None:
            return None
        pinned = RUN_MIXES.get()
        if pinned is not None and name in pinned:
            return pinned[name]  # what this drive of the thread started with
        if name not in self._mixes:
            from app.mixes import resolve_mix

            s = self.settings
            self._mixes[name] = resolve_mix(
                name, s.mixes_file, s.env, data_dir=s.data_dir, local_only=s.local_only,
                require_zdr=s.require_zdr, role_models=s.role_models if name == s.mix else None)
        if pinned is not None:
            pinned[name] = self._mixes[name]
        return self._mixes[name]

    def forget_mixes(self) -> None:
        """Read mixes.yaml and the qualification results again at the next use."""
        self._mixes.clear()

    def client_for(self, mix: Any) -> Any:
        """One guarded HTTP client per mix: it reaches the mix's hosts and nothing else."""
        from app.llm_factory import guarded_http_client

        key = (mix.name, mix.hosts, self.settings.local_only)
        if key not in self._clients:
            self._clients[key] = guarded_http_client(mix.hosts, self.transport, self.settings.local_only)
        return self._clients[key]

    def _model_of(self, mix: Any, name: str) -> Model:
        if name in self.models:
            return self.models[name]
        if self.model is not None and self.given_model:
            return self.model  # one model handed in for every role (tests)
        # Keyed by the entry itself: a model whose entry was changed is built again.
        key = (mix.name, mix.hosts, self.settings.local_only, mix.endpoints[name])
        if key not in self._built:
            from app.llm_factory import build_endpoint_model

            self._built[key] = build_endpoint_model(mix.endpoints[name], http_client=self.client_for(mix))
        return self._built[key]

    def ladder(self, role: str | None = None, mix: str | None = None) -> list[tuple[Endpoint, Model]]:
        """The models a role can be moved through, its own model first.

        With a mix: the role's ladder from the mix, in the order qualification
        gives (M5). Every model in it has passed the mix's guards. Without a
        mix: the endpoint from .env, then the LADDER_<n> entries, for every role.
        """
        active = self.mix(mix)
        if active is None:
            return [(self.settings.endpoint, self.model), *zip(self.settings.ladder, self.ladder_models)]
        return [(endpoint, self._model_of(active, endpoint.name)) for endpoint in active.ladder(role)]

    def mix_of(self, thread_id: str) -> str | None:
        return self.thread_mix.get(thread_id) or self.settings.mix

    def safety_for(self, thread_id: str) -> str:
        return self.thread_safety.get(thread_id, self.settings.safety)

    def policy_for(self, thread_id: str) -> str:
        return self.thread_policy.get(thread_id, self.settings.content_policy)

    def meta_for(self, thread_id: str) -> dict[str, bool]:
        """The metacognition features this thread runs with (`metacognition.md` G6).

        The level gives the defaults and a run can change them. The Monitor is
        never on where the graph has none.
        """
        chosen = {**meta.defaults(self.settings.metacognition), **self.thread_meta.get(thread_id, {})}
        chosen["monitor"] = chosen["monitor"] and self.settings.metacognition != "off"
        return chosen

    def limits_for(self, thread_id: str) -> Limits:
        """The process limits, with whatever was lowered for this thread."""
        return replace(self.settings.limits, **self.limit_overrides.get(thread_id, {}))

    def load_thread(self, info: Any) -> None:
        """Take a thread's stored choices into memory (info: ThreadInfo or None)."""
        if info is None:
            return
        self.thread_safety[info.thread_id] = info.safety
        self.owners[info.thread_id] = info.user_id
        self.thread_modes[info.thread_id] = info.mode
        self.thread_policy[info.thread_id] = info.content_policy
        self.thread_mix[info.thread_id] = info.mix
        if info.metacognition is not None:
            self.thread_meta[info.thread_id] = dict(info.metacognition)
        self.limit_overrides[info.thread_id] = dict(info.limits or {})
        if info.workspace is not None:
            self.bindings[info.thread_id] = info.workspace

    def user_of(self, thread_id: str) -> str:
        """The user a thread belongs to. Its files, memories and costs are kept under that user."""
        return self.owners.get(thread_id, self.settings.user_id)

    def paths(self, thread_id: str) -> ThreadPaths:
        return ThreadPaths(
            self.settings.data_dir, self.user_of(thread_id), thread_id, self.bindings.get(thread_id)
        ).ensure()


def _thread_id(config: RunnableConfig) -> str:
    return config["configurable"]["thread_id"]


def _stop_status(exc: BaseException) -> str | None:
    for kind, status in STOP_STATUSES.items():
        if isinstance(exc, kind):
            return status
    return None


def _count_retries(messages: list[Any]) -> int:
    count = 0
    for message in messages:
        for part in message.parts:
            if part.part_kind == "retry-prompt" or getattr(part, "retry", None):
                count += 1
    return count


def validate_decisions(calls: list[dict[str, Any]], decisions: Any) -> dict[str, dict[str, Any]]:
    """Check a resume value against the pending calls and normalise it."""
    if not isinstance(decisions, dict):
        raise ValueError("approval decisions must be a mapping of tool_call_id to a decision")
    clean: dict[str, dict[str, Any]] = {}
    for call in calls:
        call_id = call["tool_call_id"]
        given = decisions.get(call_id)
        if call.get("kind") == "question":
            # An ask_human question: answered in words, or the run is stopped.
            allowed = REFUSAL_DECISIONS if (call.get("args") or {}).get("refusal") else QUESTION_DECISIONS
            if not isinstance(given, dict) or given.get("decision") not in allowed:
                raise ValueError(f"question {call_id} needs an answer, or a decision to stop")
            entry = {"decision": given["decision"]}
            if entry["decision"] == "answer":
                entry["answer"] = str(given.get("answer") or "").strip()
                if not entry["answer"]:
                    raise ValueError(f"the answer to question {call_id} is empty")
            clean[call_id] = entry
            continue
        if not isinstance(given, dict) or given.get("decision") not in DECISIONS:
            raise ValueError(f"no valid decision for pending call {call_id}")
        entry: dict[str, Any] = {"decision": given["decision"]}
        if entry["decision"] == "edit":
            if not isinstance(given.get("args"), dict):
                raise ValueError(f"an edit of call {call_id} needs the edited arguments")
            entry["args"] = given["args"]
        if entry["decision"] == "reject":
            entry["message"] = str(given.get("message") or "The user rejected this tool call.")
        clean[call_id] = entry
    return clean


def build_coding_graph(runtime: Runtime, checkpointer: BaseCheckpointSaver | None = None):
    bus = runtime.bus
    # Fixed for the life of the graph: with `off` there is no Monitor node
    # (`metacognition.md` G6). Everything else is read per thread from
    # `runtime.meta_for`: the level gives the defaults and a run can change them.
    monitored = runtime.settings.metacognition != "off"

    shared = model_calls(runtime)
    position, detector_for, budget_for = shared.position, shared.detector_for, shared.budget_for
    next_history, spend = shared.next_history, shared.spend

    # --- refusals: reroute, or ask (`models-and-content.md` M5) -------------

    async def route_refusal(thread_id: str, state: AgentState, info: dict[str, Any], reroutes: int,
                            limits: Limits, announce: bool = True) -> dict[str, Any]:
        """Decide what follows a reply that was set aside. Never crosses a guard:
        the retry is one more guarded model call, on a model of the thread's
        mix that passed its guards, and the tools it proposes are gated as before."""
        ladder = shared.ladder(state, info["role"])
        pos = info["position"]
        if pos + 1 < len(ladder) and reroutes < limits.max_reroutes:
            target = ladder[pos + 1][0]
            event = {
                "role": info["role"], "call": info["call"], "verdict": info["verdict"], "trigger": info["trigger"],
                "from_model": info["model"], "from_host": info["host"],
                "to_model": target.model, "to_host": target.host,
                "position": pos + 1, "reroutes": reroutes + 1, "max_reroutes": limits.max_reroutes,
            }
            if announce:
                await bus.emit(thread_id, "reroute", event)
            return {"action": "reroute", "position": pos + 1, "event": event}
        if pos + 1 >= len(ladder):
            why = ("no other model is configured to try" if len(ladder) == 1
                   else f"every model in the ladder ({len(ladder)}) has been tried")
        else:
            why = f"the reroute limit ({limits.max_reroutes}) is reached"
        return {"action": "ask", "question": refusal.refusal_question(info, why), "why": why}

    def ask_update(state: AgentState, question: dict[str, Any], info: dict[str, Any] | None = None) -> dict[str, Any]:
        question["id"] = f"ask-{state.get('epoch', 0)}-{state.get('questions_asked', 0)}"
        update: dict[str, Any] = {"question": question, "questions_asked": 1, "pending_call": None,
                                  "approval_results": None, "status": AWAITING_APPROVAL}
        if info is not None:
            update["refusal_pending"] = info
        return update

    async def monitor_checks(state: AgentState, thread_id: str) -> dict[str, Any]:
        """What this run's extras add to the Monitor's signals (`metacognition.md` G7)."""
        features = runtime.meta_for(thread_id)
        checks: dict[str, Any] = {
            "predict": features["predict"], "confidence": features["confidence"],
            "threshold": runtime.limits_for(thread_id).confidence_threshold, "flagged": {},
        }
        if features["confidence"] and runtime.calibration is not None:
            # A model whose confidence has not tracked its results is not acted on (G5).
            known = {(row["model"], row["host"]): row["flagged"] for row in await runtime.calibration.summary()}
            for role in ("planner", "executor"):
                endpoint = shared.ladder(state, role)[position(state, role)][0]
                checks["flagged"][role] = bool(known.get((endpoint.model, endpoint.host)))
        return checks

    async def handle_refusal(
        thread_id: str, state: AgentState, info: dict[str, Any], update: dict[str, Any],
        refused: Any = None,
    ) -> int | None:
        """The ladder position to retry at, or None when the node ends here.

        With the Monitor in the graph the node ends and the Monitor decides.
        With `--metacognition off` the same decision is made here, inline.
        A rate limit is not a refusal: the step moves to the next model at
        once, in every mode, and when there is none the error ends the step.
        """
        if isinstance(refused, RateLimited):
            ladder = shared.ladder(state, info["role"])
            target = info["position"] + 1
            if target >= len(ladder):
                raise refused.error
            await shared.rotate(thread_id, info["role"], info, ladder[target][0], target)
            positions = update.get("ladder_position") or state.get("ladder_position") or {}
            update["ladder_position"] = {**positions, info["role"]: target}
            return target
        if runtime.meta_for(thread_id)["monitor"]:
            update["refusal_pending"] = info
            return None
        done = state.get("reroutes", 0) + update.get("reroutes", 0)
        step = await route_refusal(thread_id, state, info, done, runtime.limits_for(thread_id))
        if step["action"] == "reroute":
            positions = update.get("ladder_position") or state.get("ladder_position") or {}
            update["ladder_position"] = {**positions, info["role"]: step["position"]}
            update["reroutes"] = update.get("reroutes", 0) + 1
            return step["position"]
        update |= ask_update(state, step["question"], info)
        return None

    # --- nodes -------------------------------------------------------------

    async def recall_memory(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Recall memories and lessons, and take in a brief handed over with --from-thread."""
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "RecallMemory"})
        check_history_schema(state.get("history_schema"))
        try:
            return await shared.recall(state, thread_id)
        except HandoffError as exc:
            return {"status": "handoff_failed", "result": str(exc)}

    async def plan(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _thread_id(config)
        assess = runtime.meta_for(thread_id)["assess"]
        await bus.emit(thread_id, "node", {"name": "Plan"})
        limits = runtime.limits_for(thread_id)
        update: dict[str, Any] = {}
        budgets: list[Budget] = []
        mine = state.get("resume_role") == "planner"
        if mine:
            update["resume_role"] = None
        # A replan: the planner sees its earlier plan and what the monitor found.
        findings = state.get("replan_findings")
        prompt, earlier = state["task"], None
        # A follow-up: the planner keeps its conversation and is told what is new.
        follow = (state.get("turn") or 1) > 1 and not findings
        if findings:
            prompt = meta.replan_prompt(state["task"], state.get("plan") or [], findings)
            earlier = unpack_history((state.get("histories") or {}).get("planner")) or None
        elif follow:
            earlier = unpack_history((state.get("histories") or {}).get("planner")) or None
            if earlier is not None:
                prompt = meta.follow_up_prompt(state["task"], state.get("turns") or [])
        if earlier is None:
            # Memories, lessons and a brief go in a message of their own after the system prompt (A12).
            earlier = shared.head(state, system_prompt("planner", runtime.policy_for(thread_id), assess))
        if mine and state.get("context_note"):
            # The user's answer about a reply that was set aside.
            prompt = f"{prompt}\n\n{state['context_note']}"
            update["context_note"] = None
        accepted = state.get("accepted_reply") if mine else None
        pos = position(state, "planner")
        try:
            steps: list[str] | None = None
            unknowns: list[str] = []
            if accepted:
                # The user took the reply as it is: it is read as the plan.
                update["accepted_reply"] = None
                try:
                    output: Any = (parse_assessed_plan if assess else parse_plan)(accepted["text"])
                    steps = list(output.steps)
                except Exception:  # noqa: BLE001 - a reply with no list in it is one step
                    output, steps = None, [accepted["text"].strip()]
            compact = shared.compactor(state, thread_id, budgets, len(earlier or []))
            while steps is None:
                budget = await budget_for(state, thread_id, "planner", pos, lambda: update.get("reroutes", 0))
                budgets.append(budget)
                compact.use(budget, "planner", pos)
                planner = build_planner(
                    GuardedModel(shared.ladder(state, "planner")[pos][1], budget), runtime.policy_for(thread_id),
                    limits.max_tool_retries, assess,
                )
                try:
                    result = await planner.run(
                        prompt, message_history=earlier, event_stream_handler=stream_handler(budget),
                        capabilities=compact.caps)
                    # Coverage (M7): an item the user asked for is never dropped.
                    attempt = 0
                    while True:
                        output = result.output
                        steps = list(output.steps)
                        unknowns = list(getattr(output, "unknowns", []) or [])
                        left_out = coverage.missing(state["task"], steps, unknowns)
                        if not left_out:
                            break
                        if attempt >= coverage.RETRIES:
                            steps = [*steps, *left_out]
                            await bus.emit(thread_id, "coverage", {
                                "missing": left_out, "action": "added", "attempt": attempt})
                            break
                        attempt += 1
                        await bus.emit(thread_id, "coverage", {
                            "missing": left_out, "action": "sent_back", "attempt": attempt})
                        steps = None
                        result = await planner.run(
                            coverage.retry_prompt(left_out, assess), message_history=result.all_messages(),
                            capabilities=compact.caps,
                            event_stream_handler=stream_handler(budget))
                    update["histories"] = next_history(state, "planner", result.all_messages())
                except Exception as exc:  # noqa: BLE001 - a refusal is handled; anything else goes up
                    refused = _find(exc, refusal.Refused)
                    if refused is None:
                        raise
                    steps = None
                    retry_at = await handle_refusal(thread_id, state, refused.info, update, refused)
                    if retry_at is None:
                        break
                    pos = retry_at
            if steps is not None:
                update["plan"] = steps
                update["replan_findings"] = None
                features = runtime.meta_for(thread_id)
                if isinstance(output, Assessed):
                    update["plan_assessment"] = output.assessment()
                    if features["ledger"]:
                        # A replan adds the new plan's entries and keeps the old ones (G7).
                        update["ledger"] = meta.ledger_entries(
                            update["plan_assessment"], state.get("ledger") or [], state.get("replans", 0))
                        await bus.emit(thread_id, "ledger", {"entries": update["ledger"], "why": "plan"})
                if findings:
                    # The executor learns of the new plan in a message of its own.
                    update["context_note"] = meta.revised_plan_note(steps, findings)
                    listed = meta.ledger_note(update.get("ledger") or []) if features["ledger"] else ""
                    if listed:
                        update["context_note"] += "\n\n" + listed
                elif follow and (state.get("histories") or {}).get("executor"):
                    # The executor has a conversation already: the new request and its plan
                    # are a message of their own, never a change to index 0.
                    update["context_note"] = meta.follow_up_note(state["task"], steps)
                    listed = meta.ledger_note(update.get("ledger") or []) if features["ledger"] else ""
                    if listed:
                        update["context_note"] += "\n\n" + listed
                if features["confidence"]:
                    # A plan its own author doubts is looked at before anything is run.
                    seen = {**state, **update}
                    low = meta.signals(seen, [], await monitor_checks(state, thread_id))
                    update["plan_check"] = any(s.name == "planner_confidence" and s.fired for s in low) or None
        except Exception as exc:  # noqa: BLE001 - mapped to a status or re-raised
            update["status"] = _status_or_raise(exc)
            update["result"] = str(exc)
        update |= spend(budgets)
        return update

    async def execute(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _thread_id(config)
        features = runtime.meta_for(thread_id)
        assess = features["assess"]
        # The critic looks at each risky step before it runs. One more model call per step.
        full = features["critic"]
        extras = meta.executor_extras(features)
        await bus.emit(thread_id, "node", {"name": "Execute"})
        check_history_schema(state.get("history_schema"))
        paths = runtime.paths(thread_id)
        limits = runtime.limits_for(thread_id)
        safety = runtime.safety_for(thread_id)

        async def emit(type_: str, data: dict[str, Any]) -> None:
            await bus.emit(thread_id, type_, data)  # type: ignore[arg-type]

        async def live(type_: str, data: dict[str, Any]) -> None:
            await bus.publish(thread_id, type_, data)  # type: ignore[arg-type]

        pos = position(state, "executor")
        # A tool output is cut to fit the model that will read it (A11).
        fitted = replace(limits, tool_output_limit=tool_output_limit(shared.ladder(state, "executor")[pos][0], limits))
        deps = ToolDeps(
            workspace=paths.workspace, logs=paths.logs, limits=fitted, emit=emit, sandbox=runtime.sandbox,
            emit_live=live, memory=runtime.memory, user_id=runtime.user_of(thread_id), thread_id=thread_id,
            tainted=bool(state.get("tainted_by_untrusted")),
            first_taint=(state.get("taint_sources") or [None])[0],
        )
        history = unpack_history((state.get("histories") or {}).get("executor"))
        pending = state.get("pending_call")
        decisions = state.get("approval_results")
        feedback = state.get("verify_feedback")
        mine = state.get("resume_role") != "planner"
        note = state.get("context_note") if mine else None
        accepted = state.get("accepted_reply") if mine else None
        update: dict[str, Any] = {"pending_call": None, "approval_results": None, "verify_feedback": None}
        if mine:
            update |= {"context_note": None, "resume_role": None}
        budgets: list[Budget] = []
        # In `full` the executor and the critic are counted together against the limits.
        together: list[Budget] | None = [] if full else None

        async def review(calls: list[dict[str, Any]]) -> None:
            """`full`: one critic call before risky calls run or are put to the human (G6).

            A concern never lets anything through: it makes the call wait for
            the human, in every tier, with the concern shown.
            """
            risky = [call for call in calls if call["kind"] in meta.RISKY_KINDS]
            if not risky:
                return
            box: dict[str, Any] = {}
            output, declined = await shared.run_role(
                state, thread_id, "risk_critic",
                lambda model: build_risk_critic(model, runtime.policy_for(thread_id), limits.max_tool_retries),
                meta.critic_prompt(state["task"], state.get("plan") or [], risky),
                budgets=budgets, box=box, peers=together)
            found = meta.parse_critic(str(output)) if declined is None else {
                "verdict": "unavailable", "reason": f"the model {declined['model']} declined to review"}
            await bus.emit(thread_id, "critic", {
                "calls": [{"tool_call_id": c["tool_call_id"], "tool": c["tool"]} for c in risky],
                "verdict": found["verdict"], "reason": found["reason"],
                "model": budgets[-1].endpoint.model})
            for call in risky:
                call["critic"] = found
                if found["verdict"] == "concern":
                    call["needs_approval"] = True
                    call["reasons"] = [*call["reasons"], "critic"]
                    if call["reason"] in (None, "", "none"):
                        call["reason"] = "critic"

        # What the next agent run starts from: the task, the decided calls,
        # or the failing test output.
        prompt: str | None = None
        results: DeferredToolResults | None = None
        if pending and decisions is not None:
            results = _to_tool_results(pending["calls"], decisions)
        elif note and history:
            # A revised plan or the user's answer. Calls the monitor stopped
            # are closed first, so the conversation stays well-formed.
            history = _close_open_calls(history)
            prompt = note
        elif feedback:
            prompt = feedback
        elif not history:
            prompt = executor_prompt(state["task"], state.get("plan") or [])
            listed = meta.ledger_note(state.get("ledger") or []) if features["ledger"] else ""
            if listed:
                prompt += "\n\n" + listed
            if note:
                # The plan was revised, or a question answered, before the first step.
                prompt += "\n\n" + note

        def take_output(output: Any) -> None:
            if isinstance(output, Assessed):
                update["result"] = output.summary
                update["result_assessment"] = output.assessment()
            else:
                update["result"] = output
            if extras and isinstance(update["result"], str):
                # The Expect, Outcome and Ledger lines are records, not the result.
                update["result"] = meta.strip_extras(update["result"])

        messages = history
        if not history:
            # The first executor message is preceded by the context message (A12).
            messages = shared.head(
                state, system_prompt("executor", runtime.policy_for(thread_id), assess, extras)) or []
        compact = shared.compactor(state, thread_id, budgets, len(history), peers=together)
        track = compact.track
        try:
            if accepted:
                # The user took the set-aside reply as it is: it becomes the
                # step's result, and no model is called.
                update["accepted_reply"] = None
                reply = ModelMessagesTypeAdapter.validate_python([accepted["response"]])[0]
                messages = [*history, reply]
                take_output(parse_report(accepted["text"]) if assess else accepted["text"])
            while not accepted:  # one pass per model tried
                budget = await budget_for(state, thread_id, "executor", pos, lambda: update.get("reroutes", 0),
                                          peers=together)
                budgets.append(budget)
                compact.use(budget, "executor", pos)
                if features["monitor"]:  # a loop ends the step, and the Monitor decides what follows
                    budget.before_request = meta.check_before_request
                executor = build_executor(
                    GuardedModel(shared.ladder(state, "executor")[pos][1], budget),
                    runtime.policy_for(thread_id),
                    limits.max_tool_retries,
                    [*shell_tools(), *memory_tools(), *runtime.extra_tools,
                     *(runtime.mcp.coding_tools() if runtime.mcp is not None else [])],
                    assess, extras,
                )
                try:
                    with capture_run_messages() as captured:
                        compacted_before = track.compacted
                        try:
                            while True:
                                result = await executor.run(
                                    prompt,
                                    message_history=messages or None,
                                    deferred_tool_results=results,
                                    deps=deps,
                                    event_stream_handler=stream_handler(budget),
                                    capabilities=compact.caps,
                                )
                                messages = result.all_messages()
                                if not isinstance(result.output, DeferredToolRequests):
                                    take_output(result.output)
                                    break
                                tainted = bool(state.get("tainted_by_untrusted")) or bool(deps.taint_sources)
                                calls = _pending_calls(result.output, tainted, safety)
                                if full:
                                    await review(calls)
                                if any(call["needs_approval"] for call in calls):
                                    update["pending_call"] = {"calls": calls}
                                    update["status"] = AWAITING_APPROVAL
                                    break
                                # No call needs a human: run them and carry on.
                                prompt = None
                                results = _to_tool_results(calls, {})
                        except Exception:
                            # Keep what happened before the stop, including tool calls
                            # that already ran.
                            if len(captured) > len(messages) or track.compacted > compacted_before:
                                messages = list(captured)
                            raise
                    break
                except Exception as exc:  # noqa: BLE001 - a refusal is handled; anything else goes up
                    refused = _find(exc, refusal.Refused)
                    if refused is None:
                        raise
                    # The reply that was set aside is not part of the
                    # conversation. Everything before it is, so a tool call
                    # that already ran is not made again.
                    messages = _drop_empty(messages)
                    if not isinstance(refused, RateLimited):
                        messages = _drop_reply(messages)
                        prompt, results = None, None
                    elif track.grew(messages):
                        prompt, results = None, None  # the prompt is already in the conversation
                    retry_at = await handle_refusal(thread_id, state, refused.info, update, refused)
                    if retry_at is None:
                        break
                    pos = retry_at
        except Exception as exc:  # noqa: BLE001 - mapped to a status or re-raised
            messages = _drop_empty(messages)
            if not _caused_by(exc, meta.Stuck):
                update["status"] = _status_or_raise(exc)
                update["result"] = str(exc)
            # Stuck: the step ends here and the Monitor decides what follows.

        if track.grew(messages):
            update["histories"] = next_history(state, "executor", messages)
        update["tool_retries"] = track.lost_retries + _count_retries(track.new(messages))
        for message in track.new(messages):
            for part in message.parts:
                if part.part_kind == "retry-prompt" or getattr(part, "retry", None):
                    note_tool_retry(getattr(part, "tool_name", None), str(getattr(part, "content", "")))
        if extras:
            replies = [
                ("\n".join(part.content for part in message.parts if part.part_kind == "text"),
                 [part.tool_name for part in message.parts if part.part_kind == "tool-call"])
                for message in track.new(messages) if message.kind == "response"
            ]
            if features["predict"] and replies:
                update["expectations"], told = meta.record_expectations(
                    state.get("expectations") or [], replies, state.get("replans", 0))
                for event in told:
                    await bus.emit(thread_id, "expectation", event)
            if features["ledger"] and state.get("ledger"):
                marks: dict[str, tuple[str, str]] = {}
                for said, _ in replies:
                    marks |= meta.parse_ledger(said)
                entries = meta.apply_ledger(state["ledger"], marks)
                if entries != state["ledger"]:
                    update["ledger"] = entries
                    await bus.emit(thread_id, "ledger", {"entries": entries, "why": "report"})
        update |= spend(budgets)
        if deps.taint_sources:
            update["tainted_by_untrusted"] = True
            update["taint_sources"] = list(deps.taint_sources)
        if deps.changed:
            update["snapshot_sha"] = await take_snapshot(thread_id, paths.workspace, "Execute")
            update["workspace_changes"] = 1
        return update

    async def monitor(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Decide what follows a step. Deterministic; no model call."""
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "Monitor"})
        limits = runtime.limits_for(thread_id)
        messages = unpack_history((state.get("histories") or {}).get("executor"))
        # A stalled executor can be moved to a stronger model, inside the mix and its guards only.
        active = runtime.mix(state.get("mix"))
        escalations = state.get("escalations", 0)
        exec_pos = position(state, "executor")
        escalation = {
            "target": active.escalation_target("executor", exec_pos) if active is not None else None,
            "count": escalations, "max": limits.max_escalations,
            "none_why": (f"mix {active.name} has no stronger model for the executor" if active is not None
                         else "no mix is active, so there is no stronger model to move to"),
        }
        before_first_step = bool(state.get("plan_check"))
        verdict = meta.decide(dict(state), messages, limits.max_replans, escalation,
                              await monitor_checks(state, thread_id))
        verdict |= {"escalations": escalations, "max_escalations": limits.max_escalations}
        if before_first_step and verdict["decision"] == meta.CONTINUE:
            verdict["decision"] = meta.PROCEED
        # A low confidence is acted on once for the plan or result it was reported about.
        acted = [meta.confidence_key(signal["name"].split("_")[0], dict(state))
                 for signal in verdict["signals"] if signal["name"].endswith("_confidence") and signal["fired"]]
        reroutes = state.get("reroutes", 0)
        verdict |= {"reroutes": reroutes, "max_reroutes": limits.max_reroutes}

        refused = state.get("refusal_pending")
        if refused:
            # A reply was set aside as a refusal: retry the step on the next
            # model, or ask when there is none left.
            step = await route_refusal(thread_id, state, refused, reroutes, limits, announce=False)
            signal = meta.Signal(
                "refusal", True, refused["verdict"], None,
                f"the {refused['role']} model {refused['model']} gave a {refused['verdict']} refusal: "
                f"{refused['reason']}")
            verdict["signals"] = [signal.as_dict(), *verdict["signals"]]
            verdict["findings"] = [signal.detail]
            role = refused["role"]
            if step["action"] == "reroute":
                verdict |= {"decision": meta.REROUTE, "reroutes": reroutes + 1,
                            "reason": "a reply was classified as a refusal and another model is available"}
                positions = {**(state.get("ladder_position") or {}), role: step["position"]}
                update: dict[str, Any] = {
                    "monitor_decision": meta.REROUTE, "reroutes": 1, "ladder_position": positions,
                    "refusal_pending": None, "resume_role": role, "status": RUNNING,
                }
            else:
                verdict |= {"decision": meta.ASK_HUMAN,
                            "reason": f"a reply was classified as a refusal and {step['why']}"}
                update = {"monitor_decision": meta.ASK_HUMAN, "resume_role": role,
                          **ask_update(state, step["question"])}
            update["plan_check"] = None
            await bus.emit(thread_id, "monitor", verdict)
            if step["action"] == "reroute":
                await bus.emit(thread_id, "reroute", step["event"])  # after the decision that caused it
            return update

        decision = verdict["decision"]
        update = {"monitor_decision": decision, "plan_check": None}
        if acted:
            update["confidence_acted"] = acted
        if decision == meta.REPLAN:
            verdict["replans"] += 1
            # The step that got stuck is dropped, including a call it proposed.
            update |= {"replans": 1, "replan_findings": verdict["findings"], "pending_call": None,
                       "approval_results": None, "status": RUNNING}
        elif decision == meta.ESCALATE:
            rungs = shared.ladder(state, "executor")
            before, after = rungs[exec_pos][0], rungs[escalation["target"]][0]
            verdict["escalations"] += 1
            update |= {
                "escalations": 1, "pending_call": None, "approval_results": None, "status": RUNNING,
                "ladder_position": {**(state.get("ladder_position") or {}), "executor": escalation["target"]},
                "context_note": meta.escalation_note(verdict["findings"], state.get("plan") or []),
                "resume_role": None,
            }
        elif decision == meta.ASK_HUMAN:
            update |= ask_update(state, meta.question_for(verdict, dict(state)))
        await bus.emit(thread_id, "monitor", verdict)
        if decision == meta.ESCALATE:
            await bus.emit(thread_id, "escalation", {
                "role": "executor", "from_model": before.model, "from_host": before.host,
                "to_model": after.model, "to_host": after.host, "position": escalation["target"],
                "mix": active.name, "escalations": verdict["escalations"],
                "max_escalations": limits.max_escalations, "findings": verdict["findings"]})
        return update

    async def ask_human(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Pause with a question, on the same path as an approval.

        The Monitor asks when a run is stuck. A refusal with no model left to
        try is put here too, with the reply shown as it was given.
        Everything before `interrupt()` is idempotent (see ApprovalGate).
        """
        thread_id = _thread_id(config)
        question = state.get("question") or {}
        about_refusal = question.get("kind") == "refusal"
        args = {k: question[k] for k in ("question", "findings", "unknowns")}
        why = "monitor"
        if about_refusal:
            args["refusal"] = question["refusal"]
            why = "refusal"
        call = {
            "tool_call_id": question["id"],
            "tool": meta.QUESTION_TOOL,
            "kind": "question",
            "args": args,
            "needs_approval": True,
            "reason": why,
            "reasons": [why],
        }
        await bus.emit(thread_id, "node", {"name": "AskHuman"}, dedup_key=f"{question['id']}:node")
        await bus.emit(thread_id, "ask_human", {"id": question["id"], **args},
                       dedup_key=f"{question['id']}:question")

        answer = interrupt({"calls": [call]})

        chosen = validate_decisions([call], answer)[question["id"]]
        await bus.emit(thread_id, "human_answer",
                       {"id": question["id"], "decision": chosen["decision"], "answer": chosen.get("answer")},
                       dedup_key=f"{question['id']}:answer")
        closed = {"question": None, "refusal_pending": None}
        if chosen["decision"] == "stop":
            return {**closed, "status": meta.MONITOR_STOP,
                    "result": "stopped by the user at the monitor's question: " + question["question"]}
        if not about_refusal:
            return {**closed, "status": RUNNING,
                    "context_note": meta.answer_note(question["question"], chosen["answer"])}
        refused = state.get("refusal_pending") or {}
        role = refused.get("role") or question["refusal"]["role"]
        if chosen["decision"] == "accept":
            return {**closed, "status": RUNNING, "resume_role": role,
                    "accepted_reply": {"role": role, "text": refused["text"], "response": refused["response"]}}
        # An answer: the step is tried again from the top of the ladder, with
        # the user's words in a message of their own.
        positions = {**(state.get("ladder_position") or {}), role: 0}
        return {**closed, "status": RUNNING, "resume_role": role, "ladder_position": positions,
                "context_note": refusal.answer_note(chosen["answer"])}

    async def take_snapshot(thread_id: str, workspace: Path, node: str) -> str:
        """Snapshot the workspace after a node that wrote files or ran a command."""
        sha = await asyncio.to_thread(
            snapshot, runtime.settings.data_dir, thread_id, workspace, message=f"after {node}"
        )
        await bus.emit(thread_id, "snapshot", {"sha": sha, "node": node})
        return sha

    def _pending_calls(requests: DeferredToolRequests, tainted: bool, safety: str) -> list[dict[str, Any]]:
        calls = []
        for part in requests.approvals:
            # An MCP tool's kind is its classification in mcp.json; one that
            # is not classified there is held to `write`.
            external = runtime.mcp.find(part.tool_name) if runtime.mcp is not None else None
            kind = (external.kind if external is not None else None) \
                or runtime.extra_tool_kinds.get(part.tool_name) or tool_kind(part.tool_name)
            args = part.args_as_dict()
            network = kind == "shell" and bool(args.get("network"))
            decision = decide(safety, kind, tainted=tainted, network=network)  # type: ignore[arg-type]
            calls.append(
                {
                    "tool_call_id": part.tool_call_id,
                    "tool": part.tool_name,
                    "args": args,
                    "kind": kind,
                    "needs_approval": decision.needs_approval,
                    "reason": decision.reason,
                    "reasons": list(decision.reasons),
                    **({"mcp": external.row()} if external is not None else {}),
                }
            )
        return calls

    async def approval_gate(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Pause for a human decision on the stored call(s).

        LangGraph runs this node again from the top when the run is resumed,
        so everything before `interrupt()` is idempotent: the events carry a
        de-duplication key and nothing else is changed.
        """
        thread_id = _thread_id(config)
        # Calls that need no approval ride along and run with the decided ones.
        calls = [
            call for call in (state.get("pending_call") or {}).get("calls") or []
            if call["needs_approval"]
        ]
        epoch = state.get("epoch", 0)
        key = ",".join(call["tool_call_id"] for call in calls)
        await bus.emit(thread_id, "node", {"name": "ApprovalGate"}, dedup_key=f"{epoch}:gate:{key}")
        for call in calls:
            await bus.emit(
                thread_id,
                "approval_request",
                {
                    "tool_call_id": call["tool_call_id"],
                    "tool": call["tool"],
                    "args": call["args"],
                    "reason": call["reason"],
                    "reasons": call["reasons"],
                    **({"critic": call["critic"]} if call.get("critic") else {}),
                    **({"mcp": call["mcp"]} if call.get("mcp") else {}),
                },
                dedup_key=f"{epoch}:request:{call['tool_call_id']}",
            )

        answer = interrupt({"calls": calls})

        decisions = validate_decisions(calls, answer)
        for call in calls:
            decision = decisions[call["tool_call_id"]]
            await bus.emit(
                thread_id,
                "approval_decision",
                {
                    "tool_call_id": call["tool_call_id"],
                    "tool": call["tool"],
                    "decision": decision["decision"],
                    "args": decision.get("args"),
                },
                dedup_key=f"{epoch}:decision:{call['tool_call_id']}",
            )
        return {"approval_results": decisions, "status": RUNNING}

    async def test_and_verify(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Run the project's test command in the sandbox.

        A failure goes back to Execute with the output, at most
        MAX_TOOL_RETRIES times. Like any shell command, the test run is gated
        when the tier and taint say so; the pause happens here, in a node.
        Everything before `interrupt()` is idempotent (see ApprovalGate).
        """
        thread_id = _thread_id(config)
        epoch = state.get("epoch", 0)
        failures = state.get("verify_failures", 0)
        tag = f"{epoch}:verify:{failures}"
        await bus.emit(thread_id, "node", {"name": "TestAndVerify"}, dedup_key=f"{tag}:node")
        paths = runtime.paths(thread_id)
        settings = runtime.settings
        limits = runtime.limits_for(thread_id)
        command = settings.test_command or detect_test_command(paths.workspace)
        if not command:
            return {}

        decision = decide(runtime.safety_for(thread_id), "shell", tainted=bool(state.get("tainted_by_untrusted")))
        if decision.needs_approval:
            call = {
                "tool_call_id": f"verify-{epoch}-{failures}",
                "tool": "run_tests",
                "args": {"command": command},
                "kind": "shell",
                "needs_approval": True,
                "reason": decision.reason,
                "reasons": list(decision.reasons),
            }
            request = {k: call[k] for k in ("tool_call_id", "tool", "args", "reason", "reasons")}
            await bus.emit(thread_id, "approval_request", request, dedup_key=f"{tag}:request")
            answer = interrupt({"calls": [call]})
            chosen = validate_decisions([call], answer)[call["tool_call_id"]]
            await bus.emit(
                thread_id,
                "approval_decision",
                {"tool_call_id": call["tool_call_id"], "tool": "run_tests",
                 "decision": chosen["decision"], "args": chosen.get("args")},
                dedup_key=f"{tag}:decision",
            )
            if chosen["decision"] == "reject":
                return {"status": RUNNING}  # verification skipped by the user
            if chosen["decision"] == "edit":
                command = str(chosen["args"].get("command") or command)

        async def emit(type_: str, data: dict[str, Any]) -> None:
            await bus.emit(thread_id, type_, data)  # type: ignore[arg-type]

        deps = ToolDeps(
            workspace=paths.workspace, logs=paths.logs, limits=limits, emit=emit, sandbox=runtime.sandbox
        )
        await emit("tool_call", {"tool": "run_tests", "args": {"command": command}})
        async def on_output(text: str) -> None:
            await bus.publish(thread_id, "shell_output", {"text": text})

        await bus.publish(thread_id, "shell_start", {"tool": "run_tests", "command": command})
        result = await runtime.sandbox.run(command, paths.workspace, on_output=on_output)
        shown = await finish_output(
            deps, "run_tests", f"exit code: {result.exit_code}\n{result.output}",
            extra={"exit_code": result.exit_code, "network": False},
        )
        update: dict[str, Any] = {
            "status": RUNNING,
            "snapshot_sha": await take_snapshot(thread_id, paths.workspace, "TestAndVerify"),
        }
        if runtime.calibration is not None:
            # Each confidence is kept with what the tests then said, per model (G5).
            for role, key in (("planner", "plan_assessment"), ("executor", "result_assessment")):
                confidence = (state.get(key) or {}).get("confidence")
                if confidence is not None:
                    endpoint = shared.ladder(state, role)[position(state, role)][0]
                    await runtime.calibration.record(
                        runtime.user_of(thread_id), thread_id, model=endpoint.model, host=endpoint.host,
                        role=role, confidence=confidence, outcome=result.ok, kind="tests")
        if result.ok:
            return update
        update["verify_failures"] = 1
        tree = await asyncio.to_thread(tree_of, runtime.settings.data_dir, update["snapshot_sha"])
        update["verify_log"] = [{
            "signature": meta.failure_signature(result.output), "tree": tree,
            "changes": state.get("workspace_changes", 0), "replans": state.get("replans", 0),
            "turn": state.get("turn") or 1,
        }]
        if failures + 1 > limits.max_tool_retries:
            update["status"] = "tests_failed"
            update["result"] = (
                f"the test command still fails after {limits.max_tool_retries} fix attempt(s): {command}"
            )
        else:
            update["verify_feedback"] = (
                f"The test command `{command}` failed. Fix the problem, then reply with a "
                f"short summary.\n\n{shown}"
            )
        return update

    async def reflect(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Write process lessons after a run that did not go straight through (G4)."""
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "Reflect"})
        status = state.get("status")
        outcome = "done" if status == RUNNING else str(status)
        failures = state.get("verify_failures", 0)
        # A reroute alone is routine and already on record per model; it is not a reason to reflect.
        eventful = bool(outcome != "done" or state.get("replans", 0) or failures)
        events = await bus.history(thread_id) if shared.reviewed(thread_id, eventful) else []
        facts = [*shared.run_facts(state, events, outcome), f"Failed test runs: {failures}"]
        update = await shared.reflect(state, thread_id, facts, eventful, "executor")
        if status == RUNNING:
            update["status"] = DONE
        return update

    # --- routing -----------------------------------------------------------

    def role_node(state: AgentState) -> str:
        return "Plan" if state.get("resume_role") == "planner" else "Execute"

    def after_plan(state: AgentState) -> str:
        if state.get("question"):
            return "AskHuman"
        if state.get("refusal_pending"):
            return "Monitor"  # only set for a thread that runs with the Monitor
        if state.get("plan_check") and state.get("status") == RUNNING:
            return "Monitor"  # only set for a run that acts on confidence, which needs the Monitor
        return "Execute" if state.get("status") == RUNNING else END

    def after_execute(state: AgentState) -> str:
        if state.get("question"):
            return "AskHuman"
        if state.get("pending_call"):
            return "ApprovalGate"
        if state.get("status") == RUNNING:
            return "TestAndVerify"
        return END

    def after_execute_monitored(state: AgentState, config: RunnableConfig) -> str:
        if not runtime.meta_for(_thread_id(config))["monitor"]:
            return after_execute(state)  # this run switched the Monitor off
        # A run that Execute ended (a limit, a full context) is not the Monitor's to judge.
        return "Monitor" if state.get("status") in (RUNNING, AWAITING_APPROVAL) else END

    def after_monitor(state: AgentState) -> str:
        decision = state.get("monitor_decision")
        if decision == meta.REPLAN:
            return "Plan"
        if decision == meta.ASK_HUMAN:
            return "AskHuman"
        if decision == meta.REROUTE:
            return role_node(state)
        if decision in (meta.ESCALATE, meta.PROCEED):
            return "Execute"
        return after_execute(state)

    def after_ask(state: AgentState) -> str:
        return role_node(state) if state.get("status") == RUNNING else END

    def after_recall(state: AgentState) -> str:
        return "Plan" if state.get("status") == RUNNING else END

    def after_verify(state: AgentState) -> str:
        if state.get("status") == "tests_failed":
            return "Reflect"  # a failed run is what a lesson is written from
        if state.get("status") != RUNNING:
            return END
        return "Execute" if state.get("verify_feedback") else "Reflect"

    graph = StateGraph(AgentState)
    graph.add_node("RecallMemory", traced("RecallMemory", recall_memory))
    graph.add_node("Plan", traced("Plan", plan))
    graph.add_node("Execute", traced("Execute", execute))
    graph.add_node("ApprovalGate", traced("ApprovalGate", approval_gate))
    graph.add_node("TestAndVerify", traced("TestAndVerify", test_and_verify))
    graph.add_node("Reflect", traced("Reflect", reflect))
    # The pause for a question. The Monitor uses it when a run is stuck; a
    # refusal with no model left to try uses it in every mode.
    graph.add_node("AskHuman", traced("AskHuman", ask_human))
    graph.add_edge(START, "RecallMemory")
    graph.add_conditional_edges("RecallMemory", after_recall, ["Plan", END])
    if monitored:
        graph.add_node("Monitor", traced("Monitor", monitor))
        graph.add_conditional_edges("Plan", after_plan, ["Execute", "Monitor", "AskHuman", END])
        # The other three targets are for a run that switched the Monitor off.
        graph.add_conditional_edges(
            "Execute", after_execute_monitored, ["Monitor", "ApprovalGate", "TestAndVerify", "AskHuman", END])
        graph.add_conditional_edges(
            "Monitor", after_monitor, ["ApprovalGate", "TestAndVerify", "Plan", "Execute", "AskHuman", END])
    else:
        graph.add_conditional_edges("Plan", after_plan, ["Execute", "AskHuman", END])
        graph.add_conditional_edges("Execute", after_execute, ["ApprovalGate", "TestAndVerify", "AskHuman", END])
    graph.add_conditional_edges("AskHuman", after_ask, ["Execute", "Plan", END])
    graph.add_edge("ApprovalGate", "Execute")
    graph.add_conditional_edges("TestAndVerify", after_verify, ["Execute", "Reflect", END])
    graph.add_edge("Reflect", END)
    return graph.compile(checkpointer=checkpointer)


def detect_test_command(workspace: Path) -> str | None:
    """The default test command: pytest, when the workspace has Python tests."""
    skip = {".git", ".venv", "node_modules", "__pycache__"}
    for path in workspace.rglob("*.py"):
        if skip.isdisjoint(path.relative_to(workspace).parts) and (
            path.name.startswith("test_") or path.name.endswith("_test.py")
        ):
            return "python -m pytest -q -p no:cacheprovider"
    return None


def _status_or_raise(exc: BaseException) -> str:
    """The run status for a limit that was hit; any other error is re-raised."""
    seen: BaseException | None = exc
    while seen is not None:
        status = _stop_status(seen)
        if status is not None:
            return status
        seen = seen.__cause__
    raise exc


def _caused_by(exc: BaseException | None, kind: type[BaseException]) -> bool:
    while exc is not None:
        if isinstance(exc, kind):
            return True
        exc = exc.__cause__
    return False


def _find(exc: BaseException | None, kind: type[BaseException]) -> Any:
    """The exception of this kind in the chain of causes, if there is one."""
    while exc is not None:
        if isinstance(exc, kind):
            return exc
        exc = exc.__cause__
    return None


def _drop_reply(messages: list[Any]) -> list[Any]:
    """Drop a trailing model reply: the one that was set aside as a refusal."""
    while messages and messages[-1].kind == "response":
        messages = messages[:-1]
    return messages


def _close_open_calls(messages: list[Any]) -> list[Any]:
    """Answer tool calls that were proposed and then dropped by the Monitor.

    A conversation cannot go on from a tool call that has no result, so each
    gets one that says it did not run.
    """
    if not messages or messages[-1].kind != "response":
        return messages
    parts = [
        ToolReturnPart(tool_name=part.tool_name, tool_call_id=part.tool_call_id,
                       content="Not run: the monitor stopped this step before the call was made.")
        for part in messages[-1].parts if part.part_kind == "tool-call"
    ]
    return [*messages, ModelRequest(parts=parts)] if parts else messages


def _drop_empty(messages: list[Any]) -> list[Any]:
    """Drop a trailing message with no parts (left by an interrupted run)."""
    while messages and not messages[-1].parts:
        messages = messages[:-1]
    return messages


def _to_tool_results(calls: list[dict[str, Any]], decisions: dict[str, Any]) -> DeferredToolResults:
    """Turn stored calls and their decisions into what the agent run executes.

    An approved call runs with the arguments stored at the pause (the ones the
    human saw), an edited call with the edited arguments.
    """
    approvals: dict[str, ToolApproved | ToolDenied] = {}
    for call in calls:
        call_id = call["tool_call_id"]
        decision = decisions.get(call_id) or {"decision": "approve"}
        match decision["decision"]:
            case "approve":
                approvals[call_id] = ToolApproved(override_args=call["args"])
            case "edit":
                approvals[call_id] = ToolApproved(override_args=decision["args"])
            case _:
                approvals[call_id] = ToolDenied(message=decision["message"])
    return DeferredToolResults(approvals=approvals)
