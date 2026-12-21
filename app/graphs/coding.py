"""The Coding graph (`architecture.md` A1, A3).

    RecallMemory -> Plan -> Execute <-> ApprovalGate -> TestAndVerify -> Reflect

LangGraph owns the state, the checkpoints and the pause. PydanticAI owns each
model call. A write tool is never run by the model's say-so: the Execute node
stores the proposed call, the ApprovalGate node pauses for a human decision,
and Execute then runs the stored call before it makes any further model call.
"""

from __future__ import annotations

import asyncio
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

from pydantic_ai.messages import ModelRequest, ToolReturnPart

from app import metacognition as meta
from app.agents.coding import Assessed, build_executor, build_planner, executor_prompt
from app.config import Limits, Settings
from app.costs import CostCapExceeded, CostUnknown
from app.events import EventBus
from app.llm_factory import Budget, ContextFull, GuardedModel, stream_handler
from app.safety import StepLimitExceeded, decide
from app.sandbox import Sandbox
from app.snapshots import snapshot, tree_of
from app.state import (
    AgentState,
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

DECISIONS = ("approve", "reject", "edit")
QUESTION_DECISIONS = ("answer", "stop")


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
    sandbox: Sandbox | None = None
    saver: Any = None  # the checkpointer
    threads: Any = None  # app.threads.ThreadStore
    # Per-thread choices, loaded from the thread registry when a run starts.
    thread_safety: dict[str, str] = field(default_factory=dict)
    thread_policy: dict[str, str] = field(default_factory=dict)
    limit_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Threads bound to an existing directory with --workspace: id -> path.
    bindings: dict[str, Path] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sandbox is None:
            self.sandbox = Sandbox(self.settings.sandbox_image, self.settings.shell_timeout)

    def safety_for(self, thread_id: str) -> str:
        return self.thread_safety.get(thread_id, self.settings.safety)

    def policy_for(self, thread_id: str) -> str:
        return self.thread_policy.get(thread_id, self.settings.content_policy)

    def limits_for(self, thread_id: str) -> Limits:
        """The process limits, with whatever was lowered for this thread."""
        return replace(self.settings.limits, **self.limit_overrides.get(thread_id, {}))

    def load_thread(self, info: Any) -> None:
        """Take a thread's stored choices into memory (info: ThreadInfo or None)."""
        if info is None:
            return
        self.thread_safety[info.thread_id] = info.safety
        self.thread_policy[info.thread_id] = info.content_policy
        self.limit_overrides[info.thread_id] = dict(info.limits or {})
        if info.workspace is not None:
            self.bindings[info.thread_id] = info.workspace

    def paths(self, thread_id: str) -> ThreadPaths:
        return ThreadPaths(
            self.settings.data_dir, self.settings.user_id, thread_id, self.bindings.get(thread_id)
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
            if not isinstance(given, dict) or given.get("decision") not in QUESTION_DECISIONS:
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
    # Fixed for the life of the graph: with `off` there is no Monitor node,
    # no self-assessment and no extra check (`metacognition.md` G6).
    assess = runtime.settings.metacognition != "off"

    async def budget_for(state: AgentState, thread_id: str, role: str) -> Budget:
        async def emit(data: dict[str, Any]) -> None:
            await bus.emit(thread_id, "model_call", data)

        # The cap counts what the thread really spent. State can be rewound;
        # the record of model calls cannot.
        spent = (state.get("cost") or {}).get("usd", 0.0)
        if runtime.threads is not None:
            spent = max(spent, (await runtime.threads.spent(thread_id))["usd"])

        async def emit_live(type_: str, data: dict[str, Any]) -> None:
            await bus.publish(thread_id, type_, data)  # type: ignore[arg-type]

        async def emit_error(data: dict[str, Any]) -> None:
            await bus.emit(thread_id, "model_error", data)

        async def store(call: str, fields: dict[str, Any]) -> None:
            await bus.save_payload(thread_id, call, **fields)

        return Budget(
            emit_error=emit_error,
            store=store,
            endpoint=runtime.settings.endpoint,
            limits_fn=lambda: runtime.limits_for(thread_id),
            emit_live=emit_live,
            role=role,
            steps_before=state.get("step_count", 0),
            spent_before=spent,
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
        budget = await budget_for(state, thread_id, "planner")
        limits = runtime.limits_for(thread_id)
        planner = build_planner(
            GuardedModel(runtime.model, budget), runtime.policy_for(thread_id), limits.max_tool_retries, assess
        )
        update: dict[str, Any] = {}
        # A replan: the planner sees its earlier plan and what the monitor found.
        findings = state.get("replan_findings")
        prompt, earlier = state["task"], None
        if findings:
            prompt = meta.replan_prompt(state["task"], state.get("plan") or [], findings)
            earlier = unpack_history((state.get("histories") or {}).get("planner")) or None
            update["replan_findings"] = None
        try:
            result = await planner.run(
                prompt, message_history=earlier, event_stream_handler=stream_handler(budget))
            update["plan"] = list(result.output.steps)
            if isinstance(result.output, Assessed):
                update["plan_assessment"] = result.output.assessment()
            if findings:
                # The executor learns of the new plan in a message of its own.
                update["context_note"] = meta.revised_plan_note(update["plan"], findings)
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
        settings = runtime.settings
        limits = runtime.limits_for(thread_id)
        safety = runtime.safety_for(thread_id)

        async def emit(type_: str, data: dict[str, Any]) -> None:
            await bus.emit(thread_id, type_, data)  # type: ignore[arg-type]

        async def live(type_: str, data: dict[str, Any]) -> None:
            await bus.publish(thread_id, type_, data)  # type: ignore[arg-type]

        deps = ToolDeps(
            workspace=paths.workspace, logs=paths.logs, limits=limits, emit=emit, sandbox=runtime.sandbox,
            emit_live=live,
        )
        budget = await budget_for(state, thread_id, "executor")
        if assess:
            budget.before_request = meta.check_before_request
        executor = build_executor(
            GuardedModel(runtime.model, budget),
            runtime.policy_for(thread_id),
            limits.max_tool_retries,
            [*shell_tools(), *runtime.extra_tools],
            assess,
        )

        history = unpack_history((state.get("histories") or {}).get("executor"))
        pending = state.get("pending_call")
        decisions = state.get("approval_results")
        feedback = state.get("verify_feedback")
        note = state.get("context_note")
        update: dict[str, Any] = {"pending_call": None, "approval_results": None, "verify_feedback": None,
                                  "context_note": None}

        # What the next agent run starts from: the task, the decided calls,
        # or the failing test output.
        prompt: str | None = None
        results: DeferredToolResults | None = None
        if pending and decisions is not None:
            results = _to_tool_results(pending["calls"], decisions)
        elif note:
            # A revised plan or the user's answer. Calls the monitor stopped
            # are closed first, so the conversation stays well-formed.
            history = _close_open_calls(history)
            prompt = note
        elif feedback:
            prompt = feedback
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
                            event_stream_handler=stream_handler(budget),
                        )
                        messages = result.all_messages()
                        if not isinstance(result.output, DeferredToolRequests):
                            if isinstance(result.output, Assessed):
                                update["result"] = result.output.summary
                                update["result_assessment"] = result.output.assessment()
                            else:
                                update["result"] = result.output
                            break
                        tainted = bool(state.get("tainted_by_untrusted")) or bool(deps.taint_sources)
                        calls = _pending_calls(result.output, tainted, safety)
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
                    if len(captured) > len(messages):
                        messages = list(captured)
                    raise
        except Exception as exc:  # noqa: BLE001 - mapped to a status or re-raised
            messages = _drop_empty(messages)
            if not _caused_by(exc, meta.Stuck):
                update["status"] = _status_or_raise(exc)
                update["result"] = str(exc)
            # Stuck: the step ends here and the Monitor decides what follows.

        if len(messages) > len(history):
            update["histories"] = next_history(state, "executor", messages)
        update["tool_retries"] = _count_retries(messages[len(history):])
        update["step_count"] = budget.step_delta
        update["cost"] = budget.cost_delta
        if deps.taint_sources:
            update["tainted_by_untrusted"] = True
            update["taint_sources"] = list(deps.taint_sources)
        if deps.changed:
            update["snapshot_sha"] = await take_snapshot(thread_id, paths.workspace, "Execute")
            update["workspace_changes"] = 1
        return update

    async def monitor(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Decide what follows an Execute step. Deterministic; no model call."""
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "Monitor"})
        limits = runtime.limits_for(thread_id)
        messages = unpack_history((state.get("histories") or {}).get("executor"))
        verdict = meta.decide(dict(state), messages, limits.max_replans)
        decision = verdict["decision"]
        update: dict[str, Any] = {"monitor_decision": decision}
        if decision == meta.REPLAN:
            verdict["replans"] += 1
            # The step that got stuck is dropped, including a call it proposed.
            update |= {"replans": 1, "replan_findings": verdict["findings"], "pending_call": None,
                       "approval_results": None, "status": RUNNING}
        elif decision == meta.ASK_HUMAN:
            question = meta.question_for(verdict, dict(state))
            question["id"] = f"ask-{state.get('epoch', 0)}-{state.get('questions_asked', 0)}"
            update |= {"question": question, "questions_asked": 1, "pending_call": None,
                       "approval_results": None, "status": AWAITING_APPROVAL}
        await bus.emit(thread_id, "monitor", verdict)
        return update

    async def ask_human(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Pause with the Monitor's question, on the same path as an approval.

        Everything before `interrupt()` is idempotent (see ApprovalGate).
        """
        thread_id = _thread_id(config)
        question = state.get("question") or {}
        call = {
            "tool_call_id": question["id"],
            "tool": meta.QUESTION_TOOL,
            "kind": "question",
            "args": {k: question[k] for k in ("question", "findings", "unknowns")},
            "needs_approval": True,
            "reason": "monitor",
            "reasons": ["monitor"],
        }
        await bus.emit(thread_id, "node", {"name": "AskHuman"}, dedup_key=f"{question['id']}:node")
        await bus.emit(thread_id, "ask_human", {"id": question["id"], **call["args"]},
                       dedup_key=f"{question['id']}:question")

        answer = interrupt({"calls": [call]})

        chosen = validate_decisions([call], answer)[question["id"]]
        await bus.emit(thread_id, "human_answer",
                       {"id": question["id"], "decision": chosen["decision"], "answer": chosen.get("answer")},
                       dedup_key=f"{question['id']}:answer")
        if chosen["decision"] == "stop":
            return {"question": None, "status": meta.MONITOR_STOP,
                    "result": "stopped by the user at the monitor's question: " + question["question"]}
        return {"question": None, "status": RUNNING,
                "context_note": meta.answer_note(question["question"], chosen["answer"])}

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
            kind = runtime.extra_tool_kinds.get(part.tool_name) or tool_kind(part.tool_name)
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
        if result.ok:
            return update
        update["verify_failures"] = 1
        tree = await asyncio.to_thread(tree_of, runtime.settings.data_dir, update["snapshot_sha"])
        update["verify_log"] = [{
            "signature": meta.failure_signature(result.output), "tree": tree,
            "changes": state.get("workspace_changes", 0), "replans": state.get("replans", 0),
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

    def after_execute_monitored(state: AgentState) -> str:
        # A run that Execute ended (a limit, a full context) is not the Monitor's to judge.
        return "Monitor" if state.get("status") in (RUNNING, AWAITING_APPROVAL) else END

    def after_monitor(state: AgentState) -> str:
        decision = state.get("monitor_decision")
        if decision == meta.REPLAN:
            return "Plan"
        if decision == meta.ASK_HUMAN:
            return "AskHuman"
        return after_execute(state)

    def after_ask(state: AgentState) -> str:
        return "Execute" if state.get("status") == RUNNING else END

    def after_verify(state: AgentState) -> str:
        if state.get("status") != RUNNING:
            return END
        return "Execute" if state.get("verify_feedback") else "Reflect"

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
    if assess:
        graph.add_node("Monitor", monitor)
        graph.add_node("AskHuman", ask_human)
        graph.add_conditional_edges("Execute", after_execute_monitored, ["Monitor", END])
        graph.add_conditional_edges(
            "Monitor", after_monitor, ["ApprovalGate", "TestAndVerify", "Plan", "AskHuman", END])
        graph.add_conditional_edges("AskHuman", after_ask, ["Execute", END])
    else:
        graph.add_conditional_edges("Execute", after_execute, ["ApprovalGate", "TestAndVerify", END])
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
