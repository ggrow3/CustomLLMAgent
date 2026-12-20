"""The Coding graph (`architecture.md` A1, A3).

    RecallMemory -> Plan -> Execute <-> ApprovalGate -> TestAndVerify -> Reflect

LangGraph owns the state, the checkpoints and the pause. PydanticAI owns each
model call. A write tool is never run by the model's say-so: the Execute node
stores the proposed call, the ApprovalGate node pauses for a human decision,
and Execute then runs the stored call before it makes any further model call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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

from app.agents.coding import build_executor, build_planner, executor_prompt
from app.config import Settings
from app.costs import CostCapExceeded, CostUnknown
from app.events import EventBus
from app.llm_factory import Budget, ContextFull, GuardedModel
from app.safety import StepLimitExceeded, decide
from app.state import (
    AgentState,
    check_history_schema,
    history_revision,
    pack_history,
    unpack_history,
)
from app.tools.files import ToolDeps, tool_kind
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

DECISIONS = ("approve", "reject", "edit")


@dataclass
class Runtime:
    """Everything the graph's nodes need that is not graph state."""

    settings: Settings
    model: Model
    bus: EventBus
    # Extra executor tools. Used by tests (for example a tool that returns
    # untrusted content); later phases add their tools through the registry.
    extra_tools: Sequence[Tool[ToolDeps]] = ()
    extra_tool_kinds: dict[str, str] = field(default_factory=dict)

    def paths(self, thread_id: str) -> ThreadPaths:
        return ThreadPaths(self.settings.data_dir, self.settings.user_id, thread_id).ensure()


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
    settings = runtime.settings
    limits = settings.limits
    bus = runtime.bus

    def budget_for(state: AgentState, thread_id: str, role: str) -> Budget:
        async def emit(data: dict[str, Any]) -> None:
            await bus.emit(thread_id, "model_call", data)

        return Budget(
            endpoint=settings.endpoint,
            limits=limits,
            role=role,
            steps_before=state.get("step_count", 0),
            spent_before=(state.get("cost") or {}).get("usd", 0.0),
            emit=emit,
        )

    def next_history(state: AgentState, key: str, messages: list[Any]) -> dict[str, str]:
        revision = history_revision((state.get("histories") or {}).get(key))
        return {key: pack_history(messages, revision + 1)}

    # --- nodes -------------------------------------------------------------

    async def recall_memory(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        # Placeholder until Phase 8 (allowed by phase-01.md).
        await bus.emit(_thread_id(config), "node", {"name": "RecallMemory"})
        check_history_schema(state.get("history_schema"))
        return {}

    async def plan(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "Plan"})
        budget = budget_for(state, thread_id, "planner")
        planner = build_planner(
            GuardedModel(runtime.model, budget), settings.content_policy, limits.max_tool_retries
        )
        update: dict[str, Any] = {}
        try:
            result = await planner.run(state["task"])
            update["plan"] = list(result.output.steps)
            update["histories"] = next_history(state, "planner", result.all_messages())
        except Exception as exc:  # noqa: BLE001 - mapped to a status or re-raised
            update["status"] = _status_or_raise(exc)
            update["result"] = str(exc)
        update["step_count"] = budget.step_delta
        update["cost"] = budget.cost_delta
        return update

    async def execute(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "Execute"})
        check_history_schema(state.get("history_schema"))
        paths = runtime.paths(thread_id)

        async def emit(type_: str, data: dict[str, Any]) -> None:
            await bus.emit(thread_id, type_, data)  # type: ignore[arg-type]

        deps = ToolDeps(workspace=paths.workspace, logs=paths.logs, limits=limits, emit=emit)
        budget = budget_for(state, thread_id, "executor")
        executor = build_executor(
            GuardedModel(runtime.model, budget),
            settings.content_policy,
            limits.max_tool_retries,
            runtime.extra_tools,
        )

        history = unpack_history((state.get("histories") or {}).get("executor"))
        pending = state.get("pending_call")
        decisions = state.get("approval_results")
        update: dict[str, Any] = {"pending_call": None, "approval_results": None}

        # What the next agent run starts from: the task, or the decided calls.
        prompt: str | None = None
        results: DeferredToolResults | None = None
        if pending and decisions:
            results = _to_tool_results(pending["calls"], decisions)
        elif not history:
            prompt = executor_prompt(state["task"], state.get("plan") or [])

        messages = history
        try:
            with capture_run_messages() as captured:
                try:
                    while True:
                        result = await executor.run(
                            prompt,
                            message_history=messages or None,
                            deferred_tool_results=results,
                            deps=deps,
                        )
                        messages = result.all_messages()
                        if not isinstance(result.output, DeferredToolRequests):
                            update["result"] = result.output
                            break
                        tainted = bool(state.get("tainted_by_untrusted")) or bool(deps.taint_sources)
                        calls = _pending_calls(result.output, tainted)
                        if any(call["needs_approval"] for call in calls):
                            update["pending_call"] = {"calls": calls}
                            update["status"] = AWAITING_APPROVAL
                            break
                        # No call needs a human (not reachable in the `safe`
                        # tier): run them and carry on.
                        prompt = None
                        results = DeferredToolResults(
                            approvals={c["tool_call_id"]: ToolApproved() for c in calls}
                        )
                except Exception:
                    # Keep what happened before the stop, including tool calls
                    # that already ran.
                    if len(captured) > len(messages):
                        messages = list(captured)
                    raise
        except Exception as exc:  # noqa: BLE001 - mapped to a status or re-raised
            update["status"] = _status_or_raise(exc)
            update["result"] = str(exc)
            messages = _drop_empty(messages)

        if len(messages) > len(history):
            update["histories"] = next_history(state, "executor", messages)
        update["tool_retries"] = _count_retries(messages[len(history):])
        update["step_count"] = budget.step_delta
        update["cost"] = budget.cost_delta
        if deps.taint_sources:
            update["tainted_by_untrusted"] = True
            update["taint_sources"] = list(deps.taint_sources)
        return update

    def _pending_calls(requests: DeferredToolRequests, tainted: bool) -> list[dict[str, Any]]:
        calls = []
        for part in requests.approvals:
            kind = runtime.extra_tool_kinds.get(part.tool_name) or tool_kind(part.tool_name)
            decision = decide(settings.safety, kind, tainted=tainted)  # type: ignore[arg-type]
            calls.append(
                {
                    "tool_call_id": part.tool_call_id,
                    "tool": part.tool_name,
                    "args": part.args_as_dict(),
                    "kind": kind,
                    "needs_approval": decision.needs_approval,
                    "reason": decision.reason,
                    "reasons": list(decision.reasons),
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
        calls = (state.get("pending_call") or {}).get("calls") or []
        key = ",".join(call["tool_call_id"] for call in calls)
        await bus.emit(thread_id, "node", {"name": "ApprovalGate"}, dedup_key=f"gate:{key}")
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
                },
                dedup_key=f"request:{call['tool_call_id']}",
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
                dedup_key=f"decision:{call['tool_call_id']}",
            )
        return {"approval_results": decisions, "status": RUNNING}

    async def test_and_verify(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        # Placeholder until Phase 2 (allowed by phase-01.md).
        await bus.emit(_thread_id(config), "node", {"name": "TestAndVerify"})
        return {}

    async def reflect(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        # Placeholder until Phase 8 (allowed by phase-01.md).
        await bus.emit(_thread_id(config), "node", {"name": "Reflect"})
        return {"status": DONE}

    # --- routing -----------------------------------------------------------

    def after_plan(state: AgentState) -> str:
        return "Execute" if state.get("status") == RUNNING else END

    def after_execute(state: AgentState) -> str:
        if state.get("pending_call"):
            return "ApprovalGate"
        if state.get("status") == RUNNING:
            return "TestAndVerify"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("RecallMemory", recall_memory)
    graph.add_node("Plan", plan)
    graph.add_node("Execute", execute)
    graph.add_node("ApprovalGate", approval_gate)
    graph.add_node("TestAndVerify", test_and_verify)
    graph.add_node("Reflect", reflect)
    graph.add_edge(START, "RecallMemory")
    graph.add_edge("RecallMemory", "Plan")
    graph.add_conditional_edges("Plan", after_plan, ["Execute", END])
    graph.add_conditional_edges("Execute", after_execute, ["ApprovalGate", "TestAndVerify", END])
    graph.add_edge("ApprovalGate", "Execute")
    graph.add_edge("TestAndVerify", "Reflect")
    graph.add_edge("Reflect", END)
    return graph.compile(checkpointer=checkpointer)


def _status_or_raise(exc: BaseException) -> str:
    """The run status for a limit that was hit; any other error is re-raised."""
    seen: BaseException | None = exc
    while seen is not None:
        status = _stop_status(seen)
        if status is not None:
            return status
        seen = seen.__cause__
    raise exc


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
        decision = decisions[call_id]
        match decision["decision"]:
            case "approve":
                approvals[call_id] = ToolApproved(override_args=call["args"])
            case "edit":
                approvals[call_id] = ToolApproved(override_args=decision["args"])
            case _:
                approvals[call_id] = ToolDenied(message=decision["message"])
    return DeferredToolResults(approvals=approvals)
