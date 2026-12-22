"""Graph state and its reducers (`architecture.md` A2).

State is plain, serialisable data. Every field that parallel branches can
write has an explicit reducer.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

import pydantic_ai
from pydantic_ai import ModelMessage, ModelMessagesTypeAdapter

HISTORY_SCHEMA = pydantic_ai.__version__


class HistoryConflict(Exception):
    """Two writers updated the same history key from the same base."""


class HistorySchemaMismatch(Exception):
    """Stored message history was written by a different pydantic-ai version."""

    def __init__(self, stored: str, installed: str) -> None:
        super().__init__(
            f"message history was stored with pydantic-ai {stored}, "
            f"but pydantic-ai {installed} is installed"
        )
        self.stored = stored
        self.installed = installed


# --- message history -------------------------------------------------------
#
# A history value is a string: a revision number, a newline, then the JSON
# produced by ModelMessagesTypeAdapter.dump_json(). The revision lets the
# reducer tell a normal sequential update (revision + 1) from two parallel
# writers that both started from the same revision.


def pack_history(messages: list[ModelMessage], revision: int) -> str:
    body = ModelMessagesTypeAdapter.dump_json(messages).decode("utf-8")
    return f"{revision}\n{body}"


def history_revision(packed: str | None) -> int:
    if not packed:
        return 0
    return int(packed.split("\n", 1)[0])


def unpack_history(packed: str | None) -> list[ModelMessage]:
    if not packed:
        return []
    _, body = packed.split("\n", 1)
    return list(ModelMessagesTypeAdapter.validate_json(body))


def check_history_schema(stored: str | None) -> None:
    if stored and stored != HISTORY_SCHEMA:
        raise HistorySchemaMismatch(stored, HISTORY_SCHEMA)


# --- reducers --------------------------------------------------------------


def merge_histories(left: dict[str, str] | None, right: dict[str, str] | None) -> dict[str, str]:
    merged = dict(left or {})
    for key, value in (right or {}).items():
        current = merged.get(key)
        if history_revision(value) != history_revision(current) + 1:
            raise HistoryConflict(
                f"history key {key!r}: expected revision "
                f"{history_revision(current) + 1}, got {history_revision(value)} "
                "(two writers to one key)"
            )
        merged[key] = value
    return merged


def logical_or(left: bool | None, right: bool | None) -> bool:
    return bool(left) or bool(right)


def sum_tallies(left: dict[str, dict[str, int]] | None, right: dict[str, dict[str, int]] | None):
    """Per-role, per-model refusal counts: {"role|model": {"calls", "soft", "hard"}}."""
    merged = {key: dict(value) for key, value in (left or {}).items()}
    for key, value in (right or {}).items():
        target = merged.setdefault(key, {})
        for name, count in value.items():
            target[name] = target.get(name, 0) + count
    return merged


def merge_records(left: dict[str, dict[str, Any]] | None, right: dict[str, dict[str, Any]] | None):
    """Records keyed by id, written by parallel branches. A later record for a key
    is laid over the earlier one; `branches` (who read a source) is a union."""
    merged = {key: dict(value) for key, value in (left or {}).items()}
    for key, value in (right or {}).items():
        old = merged.get(key, {})
        new = {**old, **value}
        if "branches" in old or "branches" in value:
            new["branches"] = sorted({*old.get("branches", []), *value.get("branches", [])})
        merged[key] = new
    return merged


def empty_cost() -> dict[str, Any]:
    return {
        "usd": 0.0,
        "priced_calls": 0,
        "local_calls": 0,
        "unknown_calls": 0,
        "tokens_in": 0,
        "tokens_out": 0,
    }


def sum_cost(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    total = empty_cost()
    for part in (left, right):
        for key, value in (part or {}).items():
            total[key] = total.get(key, 0) + value
    return total


class AgentState(TypedDict, total=False):
    # Run identity and inputs.
    task: str
    mode: str
    history_schema: str
    status: str
    plan: list[str]
    result: str

    # Message histories, one key per agent.
    histories: Annotated[dict[str, str], merge_histories]

    # Taint (A9). The flag can never return to false.
    tainted_by_untrusted: Annotated[bool, logical_or]
    taint_sources: Annotated[list[dict[str, Any]], operator.add]

    # Counters and cost: nodes return deltas, reducers sum them.
    step_count: Annotated[int, operator.add]
    tool_retries: Annotated[int, operator.add]
    replans: Annotated[int, operator.add]
    reroutes: Annotated[int, operator.add]
    escalations: Annotated[int, operator.add]
    cost: Annotated[dict[str, Any], sum_cost]

    # Approval hand-off (A3). Only the Execute node writes pending_call;
    # only the ApprovalGate node writes approval_results.
    pending_call: dict[str, Any] | None
    approval_results: dict[str, Any] | None

    # Workspace snapshot: the shadow-repo commit that matches this state.
    snapshot_sha: str | None

    # Test feedback loop: the failing output on its way back to Execute.
    verify_feedback: str | None
    verify_failures: Annotated[int, operator.add]

    # Incremented by rewind, so that a replayed step reports its events again.
    epoch: int

    # Follow-ups: a new prompt on a thread that has ended. `turn` counts the
    # prompts; `turns` keeps what each earlier one asked and how it ended.
    turn: int
    turns: list[dict[str, Any]]
    round_base: int  # research: the rounds that earlier prompts used

    # Metacognition (`metacognition.md`). All of it stays empty with
    # --metacognition off.
    plan_assessment: dict[str, Any] | None  # confidence, assumptions, unknowns
    result_assessment: dict[str, Any] | None
    monitor_decision: str | None  # the Monitor's last decision; read by routing
    # Per-run extras (`metacognition.md` G7).
    expectations: list[dict[str, Any]] | None  # what the executor expected of each call, and how it went
    ledger: list[dict[str, Any]] | None  # the plan's assumptions and unknowns, with their status
    confidence_acted: Annotated[list[str], operator.add]  # plans and results a low confidence was acted on for
    retrospective: str | None
    plan_check: bool | None  # the plan's confidence is low: the Monitor looks before the first step
    replan_findings: list[str] | None  # on its way to the planner
    context_note: str | None  # on its way to the executor, as a message of its own
    question: dict[str, Any] | None  # an ask_human question waiting for its answer
    questions_asked: Annotated[int, operator.add]
    workspace_changes: Annotated[int, operator.add]
    # Failing test runs: {signature, tree, changes, replans}.
    verify_log: Annotated[list[dict[str, Any]], operator.add]

    # Refusal handling (`models-and-content.md` M4, M5). Not metacognition:
    # it works the same with --metacognition off.
    ladder_position: dict[str, int]  # role -> index into the role's ladder
    # The model mix this thread runs on (config/mixes.yaml). None: the endpoint from .env.
    mix: str | None
    refusal_counts: Annotated[dict[str, dict[str, int]], sum_tallies]
    refusal_pending: dict[str, Any] | None  # a reply that was set aside, awaiting a decision
    accepted_reply: dict[str, Any] | None  # a set-aside reply the user chose to keep
    resume_role: str | None  # the role the next node runs for, after a reroute or an answer

    # Research (`phase-07.md`). Branches run in parallel, so what they write
    # has a reducer; the rest is written by nodes that run alone.
    queries: list[dict[str, Any]]  # the sub-questions being fanned out: {id, question, round}
    research_round: int
    branches: Annotated[dict[str, dict[str, Any]], merge_records]  # branch id -> its record
    sources: Annotated[dict[str, dict[str, Any]], merge_records]  # URL -> what was read there
    claims: list[dict[str, Any]] | None  # every claim after the citation check
    gaps: list[str]
    report_body: str | None

    # Memory, lessons and handoffs (`phase-08.md`).
    context: str | None  # the context message: memories, lessons, a brief, the date (A12)
    from_thread: str | None  # the thread whose brief this run was given
    style: str | None

    # Writing (`phase-08.md`).
    outline: list[str]
    drafts: list[dict[str, Any]]  # one record per version: {version, author, reason, words, ...}
    critiques: list[dict[str, Any]]  # one per critique: {of, verdict, issues, checks, guard}
    revisions: Annotated[int, operator.add]  # revisions the critic asked for
    needs_critique: bool  # the latest version has not been judged yet
    user_input: dict[str, Any] | None  # the user's edit and note, on their way to the writer


# What a follow-up counts again from zero: the limits are per prompt. The cost
# cap is not here: it counts what the whole thread has spent.
TURN_COUNTERS = ("step_count", "tool_retries", "replans", "reroutes", "escalations", "verify_failures",
                 "questions_asked", "workspace_changes", "revisions")


def follow_up_state(values: dict[str, Any], task: str, snapshot_sha: str | None) -> AgentState:
    """What a follow-up prompt puts into a thread that has ended.

    Kept: the histories (so each agent remembers the conversation), the taint,
    the files, the ladder positions, and for research the sources and claims.
    Started again: the plan, the result, the assessments and the counters,
    which have reducers that add, so each is given back as a negative delta.
    A new epoch, so the steps of this prompt report their events again.
    """
    turn = values.get("turn") or 1
    done = {"turn": turn, "task": values.get("task"), "status": values.get("status"),
            "result": values.get("result"), "steps": values.get("step_count", 0)}
    counters: dict[str, Any] = {name: -(values.get(name) or 0) for name in TURN_COUNTERS}
    return AgentState(  # type: ignore[typeddict-item]
        task=task, status="running", result="", plan=[], turn=turn + 1,
        turns=[*(values.get("turns") or []), done], epoch=(values.get("epoch") or 0) + 1,
        snapshot_sha=snapshot_sha, round_base=values.get("research_round") or 0, queries=[], gaps=[],
        report_body=None, plan_assessment=None, result_assessment=None, monitor_decision=None,
        expectations=None, ledger=None, retrospective=None, plan_check=None, replan_findings=None,
        context_note=None, question=None, pending_call=None, approval_results=None, verify_feedback=None,
        refusal_pending=None, accepted_reply=None, resume_role=None, **counters,
    )


def initial_state(task: str, mode: str = "coding", snapshot_sha: str | None = None, *,
                  style: str | None = None, from_thread: str | None = None, mix: str | None = None) -> AgentState:
    return AgentState(
        mix=mix,
        task=task,
        mode=mode,
        history_schema=HISTORY_SCHEMA,
        status="running",
        plan=[],
        histories={},
        tainted_by_untrusted=False,
        taint_sources=[],
        step_count=0,
        tool_retries=0,
        replans=0,
        reroutes=0,
        escalations=0,
        cost=empty_cost(),
        pending_call=None,
        approval_results=None,
        snapshot_sha=snapshot_sha,
        verify_feedback=None,
        verify_failures=0,
        epoch=0,
        turn=1,
        turns=[],
        round_base=0,
        plan_assessment=None,
        result_assessment=None,
        monitor_decision=None,
        replan_findings=None,
        context_note=None,
        question=None,
        questions_asked=0,
        workspace_changes=0,
        verify_log=[],
        ladder_position={},
        refusal_counts={},
        refusal_pending=None,
        accepted_reply=None,
        resume_role=None,
        queries=[],
        research_round=1,
        branches={},
        sources={},
        claims=None,
        gaps=[],
        report_body=None,
        context=None,
        from_thread=from_thread,
        style=style,
        outline=[],
        drafts=[],
        critiques=[],
        revisions=0,
        needs_critique=False,
        user_input=None,
    )
