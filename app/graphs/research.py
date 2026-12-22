"""The Research graph (`phase-07.md`, `architecture.md` A2, A9, A13).

    RecallMemory -> PlanQueries -> ParallelResearch (one per sub-question, in parallel)
                 -> Monitor -> VerifyCitations -> SynthesizeReport

Each branch is a research agent with read-only web tools. It writes its own
history key and returns only values that have a reducer, so branches merge
without loss. Everything the branches read is untrusted: the thread is
tainted from the first search or fetch.

Synthesis may name what is still unanswered. That starts one more round of
branches, once; whatever is still open after it is reported as a gap.
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic_ai import capture_run_messages

from app import metacognition as meta
from app import refusal
from app.agents.research import (
    build_brief,
    build_query_planner,
    build_report,
    build_researcher,
    build_synthesizer,
    brief_json,
    check_claim,
    parse_findings,
    parse_synthesis,
    researcher_prompt,
    source_key,
    synthesis_prompt,
    unique,
)
from app.graphs.coding import (
    DONE,
    RUNNING,
    Runtime,
    _count_retries,
    _drop_empty,
    _drop_reply,
    _find,
    _stop_status,
    _thread_id,
)
from app.graphs.common import model_calls
from app.policy import system_prompt
from app.llm_factory import Budget, GuardedModel, stream_handler
from app.telemetry import traced
from app.state import AgentState, check_history_schema, pack_history
from app.tools.research import ResearchDeps
from app.workspace import atomic_write_bytes

REPORT_FILE = "report.md"
BRIEF_FILE = "brief.json"
MAX_ROUNDS = 2  # the first round, and at most one more for what synthesis found missing


def _limit_status(exc: BaseException | None) -> str | None:
    while exc is not None:
        status = _stop_status(exc)
        if status is not None:
            return status
        exc = exc.__cause__
    return None


def build_research_graph(runtime: Runtime, checkpointer: BaseCheckpointSaver | None = None):
    bus = runtime.bus
    calls = model_calls(runtime)
    # With `off` the graph has no Monitor node; a run can also switch it off for itself.
    monitored = runtime.settings.metacognition != "off"
    web_settings = runtime.settings.web

    def peers_for(thread_id: str, state: AgentState) -> list[Budget]:
        """The budgets of this round's branches: they share the step limit and the cost cap."""
        key = (thread_id, state.get("epoch", 0), state.get("research_round", 1))
        return runtime.peers.setdefault(key, [])

    run_role, moved = calls.run_role, calls.moved

    # --- nodes -------------------------------------------------------------

    async def recall_memory(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "RecallMemory"})
        check_history_schema(state.get("history_schema"))
        return await calls.recall(state, thread_id)

    async def plan_queries(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Split the question into sub-questions, one per research branch."""
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "PlanQueries"})
        limits = runtime.limits_for(thread_id)
        most = max(1, web_settings.max_branches)
        budgets: list[Budget] = []
        box: dict[str, Any] = {}
        # A follow-up question goes on from the rounds the earlier ones used, so no branch id is reused.
        first = (state.get("round_base") or 0) + 1
        update: dict[str, Any] = {"research_round": first}
        prompt = f"{meta.full_question(state['task'], state.get('turns') or [])}\n\n(Give at most {most} sub-questions.)"
        try:
            plan, refused = await run_role(
                state, thread_id, "planner",
                lambda model: build_query_planner(model, runtime.policy_for(thread_id), limits.max_tool_retries),
                prompt, budgets=budgets, box=box,
                history=calls.head(state, system_prompt("query_planner", runtime.policy_for(thread_id))))
            if refused is not None:
                # No model would split the question. It is researched as it was asked.
                questions = [state["task"]]
                await bus.emit(thread_id, "control", {
                    "action": "question not split",
                    "detail": f"the planner model {refused['model']} refused ({refused['reason']}); "
                              "the question is researched as one branch"})
            else:
                questions = unique(list(plan.steps))
            if len(questions) > most:
                await bus.emit(thread_id, "control", {
                    "action": "sub-questions limited",
                    "detail": f"kept the first {most} of {len(questions)}; left for the gap check: "
                              + "; ".join(questions[most:])})
                questions = questions[:most]
            update["queries"] = [{"id": f"r{first}-b{n}", "question": q, "round": first}
                                 for n, q in enumerate(questions, 1)]
            update["plan"] = questions
            if box["messages"]:
                update["histories"] = calls.next_history(state, "planner", box["messages"])
        except Exception as exc:  # noqa: BLE001 - a limit becomes a status; anything else goes up
            status = _limit_status(exc)
            if status is None:
                raise
            update |= {"status": status, "result": str(exc)}
        update |= calls.spend(budgets) | moved(state, "planner", box)
        runtime.peers.pop((thread_id, state.get("epoch", 0), first), None)
        return update

    def fan_out(state: AgentState) -> Any:
        """One branch per sub-question, all in the same step."""
        if state.get("status") != RUNNING or not state.get("queries"):
            return END
        carried = {key: state.get(key) for key in (
            "task", "step_count", "cost", "reroutes", "refusal_counts", "ladder_position",
            "tainted_by_untrusted", "epoch", "research_round", "history_schema")}
        return [Send("ParallelResearch", {**carried, "branch": query}) for query in state["queries"]]

    async def research_branch(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
        """One research agent answering one sub-question.

        Parallel branches write to the same state, so this returns only values
        that have a reducer: its own history key, its own entry in `branches`,
        the sources it read, and sums.
        """
        thread_id = _thread_id(config)
        branch = state["branch"]
        bid = branch["id"]
        epoch = state.get("epoch", 0)
        tag = {"branch": bid}
        await bus.emit(thread_id, "node", {"name": "ParallelResearch", **tag}, dedup_key=f"{epoch}:{bid}:node")
        await bus.emit(thread_id, "branch_start", {"id": bid, "question": branch["question"],
                                                    "round": branch["round"]}, dedup_key=f"{epoch}:{bid}:start")
        limits = runtime.limits_for(thread_id)

        async def emit(type_: str, data: dict[str, Any]) -> None:
            await bus.emit(thread_id, type_, data)  # type: ignore[arg-type]

        deps = ResearchDeps(web=runtime.web, emit=emit, branch=bid, page_chars=web_settings.page_chars)
        budgets: list[Budget] = []
        box: dict[str, Any] = {}
        record: dict[str, Any] = {"id": bid, "question": branch["question"], "round": branch["round"],
                                  "status": "done", "claims": [], "unanswered": None, "refusal": None, "error": None}
        try:
            output, refused = await run_role(
                state, thread_id, "researcher",  # type: ignore[arg-type]
                lambda model: build_researcher(
                    model, runtime.policy_for(thread_id), limits.max_tool_retries,
                    runtime.mcp.research_tools() if runtime.mcp is not None else ()),
                researcher_prompt(state["task"], branch["question"], runtime.web.no_web),
                budgets=budgets, box=box, deps=deps, tag=tag, peers=peers_for(thread_id, state))  # type: ignore[arg-type]
            if refused is not None:
                # No model left to try: the reply is kept as it was given, and the question stays open.
                record |= {"status": "refused", "unanswered": "every model tried declined this sub-question",
                           "refusal": {k: refused[k] for k in ("model", "host", "verdict", "reason", "text")}}
            else:
                record["claims"], record["unanswered"] = parse_findings(str(output), bid)
                if not record["claims"] and not record["unanswered"]:
                    record["unanswered"] = "the research agent reported no findings"
        except Exception as exc:  # noqa: BLE001 - a limit ends the branch; anything else goes up
            status = _limit_status(exc)
            if status is None:
                raise
            record |= {"status": status, "error": str(exc), "unanswered": f"the branch was stopped: {exc}"}

        messages = box.get("messages") or []
        spent = calls.spend(budgets)
        record |= {"cost": spent["cost"], "steps": spent["step_count"], "sources": sorted(deps.sources),
                   "searches": deps.searches}
        update: dict[str, Any] = {
            **spent,
            "branches": {bid: record},
            "sources": deps.sources,
            "tool_retries": _count_retries(messages),
            "reroutes": box.get("reroutes", 0),
        }
        if messages:
            # A key of its own, so parallel branches never write the same one (A2).
            update["histories"] = {f"research:{bid}": pack_history(messages, 1)}
        if deps.taint_sources:
            update["tainted_by_untrusted"] = True
            update["taint_sources"] = list(deps.taint_sources)
        await bus.emit(thread_id, "branch_end", {
            "id": bid, "status": record["status"], "claims": len(record["claims"]),
            "sources": len(deps.sources), "unanswered": record["unanswered"], "cost": spent["cost"],
            "steps": spent["step_count"], "error": record["error"],
        })
        return update

    def stopped_branch(state: AgentState) -> dict[str, Any] | None:
        """A limit that ended a branch ends the run, with that limit as its status."""
        for record in (state.get("branches") or {}).values():
            if record["round"] == state.get("research_round", 1) and record["status"] not in ("done", "refused"):
                return {"status": record["status"], "result": record["error"]}
        return None

    async def monitor(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Look at the round's branches. Deterministic; no model call (`metacognition.md` G2)."""
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "Monitor"})
        limits = runtime.limits_for(thread_id)
        round_ = state.get("research_round", 1)
        mine = [b for b in (state.get("branches") or {}).values() if b["round"] == round_]

        def signal(name: str, hit: list[dict[str, Any]], what: str) -> dict[str, Any]:
            detail = f"{what}: " + ", ".join(b["id"] for b in hit) if hit else f"no branch {what.split(' ', 1)[1]}"
            return {"name": name, "fired": bool(hit), "value": len(hit), "limit": 1, "detail": detail}

        web_on = not runtime.web.no_web
        signals = [
            signal("branch_stopped", [b for b in mine if b["status"] not in ("done", "refused")],
                   "branches stopped by a limit"),
            signal("branch_refused", [b for b in mine if b["status"] == "refused"], "branches refused by every model"),
            signal("branch_without_sources", [b for b in mine if web_on and not b["sources"]],
                   "branches read no source"),
            signal("branch_unanswered", [b for b in mine if b["unanswered"]], "branches left their question open"),
        ]
        findings = [s["detail"] for s in signals if s["fired"]]
        stop = stopped_branch(state)
        verdict = {
            "decision": "continue", "signals": signals, "findings": findings,
            "reason": ("a branch was stopped by a limit, so the run ends" if stop else
                       "open questions are handled after synthesis, with at most one more round" if findings
                       else "no signal fired"),
            "replans": state.get("replans", 0), "max_replans": limits.max_replans,
            "reroutes": state.get("reroutes", 0), "max_reroutes": limits.max_reroutes, "round": round_,
        }
        await bus.emit(thread_id, "monitor", verdict)
        return {"monitor_decision": "continue", **(stop or {})}

    async def verify_citations(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Check every claim against the text that was read at its cited URL. No model call."""
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "VerifyCitations"})
        stop = stopped_branch(state) if state.get("status") == RUNNING else None
        if stop:
            return stop
        sources = state.get("sources") or {}
        no_web = runtime.web.no_web
        checked: list[dict[str, Any]] = []
        for record in sorted((state.get("branches") or {}).values(), key=lambda b: (b["round"], b["id"])):
            for claim in record["claims"]:
                if no_web and not claim.get("url"):
                    # Nothing could be fetched, so nothing could be checked. Kept, and marked.
                    verified, dropped, reason = False, False, "not checked: web access was off"
                else:
                    read = sources.get(source_key(claim["url"])) if claim.get("url") else None
                    page = await runtime.web.text_of(claim["url"]) if read and read.get("ok") else None
                    verified, reason = check_claim(claim, page)
                    dropped = not verified
                checked.append({**claim, "verified": verified, "dropped": dropped, "reason": reason})
        cited = {source_key(c["url"]) for c in checked if c["verified"]}
        marked = {key: {**source, "cited": key in cited} for key, source in sources.items()}
        dropped_count = sum(c["dropped"] for c in checked)
        await bus.emit(thread_id, "verify", {
            "total": len(checked), "verified": sum(c["verified"] for c in checked), "dropped": dropped_count,
            # A signal for the Monitor's record (G2): how often a citation did not hold.
            "failure_rate": round(dropped_count / len(checked), 3) if checked else None,
            "claims": [{k: c[k] for k in ("id", "branch", "text", "url", "quote", "confidence", "verified",
                                          "dropped", "reason")} for c in checked],
        })
        return {"claims": checked, "sources": marked}

    async def synthesize_report(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Write the report from the claims that held, and decide whether one more round is needed."""
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "SynthesizeReport"})
        limits = runtime.limits_for(thread_id)
        round_ = state.get("research_round", 1)
        no_web = runtime.web.no_web
        claims = state.get("claims") or []
        kept = [c for c in claims if not c["dropped"]]
        branches = list((state.get("branches") or {}).values())
        open_now = [b["question"] for b in branches if b["round"] == round_ and b["unanswered"]]
        budgets: list[Budget] = []
        box: dict[str, Any] = {}
        update: dict[str, Any] = {}
        body, unknowns = "", []
        try:
            if kept:
                output, refused = await run_role(
                    state, thread_id, "synthesiser",
                    lambda model: build_synthesizer(model, runtime.policy_for(thread_id), limits.max_tool_retries),
                    synthesis_prompt(meta.full_question(state["task"], state.get("turns") or []), kept, open_now,
                                     no_web), budgets=budgets, box=box)
                if refused is not None:
                    # The claims are not lost because no model would summarise them.
                    body = ("No model would write the summary. The last reply, exactly as it was given "
                            f"by {refused['model']}:\n\n> " + refused["text"].replace("\n", "\n> "))
                else:
                    body, unknowns = parse_synthesis(str(output))
                if box["messages"]:
                    update["histories"] = calls.next_history(state, "synthesiser", box["messages"])
            else:
                body = "No claim passed the citation check, so there is nothing to summarise."
        except Exception as exc:  # noqa: BLE001 - a limit becomes a status; anything else goes up
            status = _limit_status(exc)
            if status is None:
                raise
            update |= {"status": status, "result": str(exc)}
            return update | calls.spend(budgets) | moved(state, "synthesiser", box)
        update |= calls.spend(budgets) | moved(state, "synthesiser", box)

        gaps = unique([*open_now, *unknowns])
        if gaps and round_ - (state.get("round_base") or 0) < MAX_ROUNDS and not no_web:
            # One more round, for what is still unanswered. There is never a third.
            again = gaps[: max(1, web_settings.max_branches)]
            queries = [{"id": f"r{round_ + 1}-b{n}", "question": q, "round": round_ + 1}
                       for n, q in enumerate(again, 1)]
            await bus.emit(thread_id, "round", {"round": round_ + 1, "questions": again,
                                                "left_out": gaps[len(again):]})
            runtime.peers.pop((thread_id, state.get("epoch", 0), round_ + 1), None)
            return update | {"research_round": round_ + 1, "queries": queries, "gaps": gaps}

        brief = build_brief(thread_id, state["task"], claims, gaps, state.get("sources") or {}, no_web)
        report = build_report(brief, body)
        folder = runtime.paths(thread_id).artifacts
        await asyncio.to_thread(atomic_write_bytes, folder / REPORT_FILE, report.encode("utf-8"))
        await asyncio.to_thread(atomic_write_bytes, folder / BRIEF_FILE, brief_json(brief).encode("utf-8"))
        uncited = [s["url"] for s in brief["sources"] if not s["cited"]]
        await bus.emit(thread_id, "report", {
            "files": [REPORT_FILE, BRIEF_FILE], "claims": len(brief["claims"]), "dropped": len(brief["dropped"]),
            "gaps": gaps, "sources": len(brief["sources"]), "uncited": len(uncited), "rounds": round_,
        })
        summary = (f"{REPORT_FILE}: {len(brief['claims'])} claim(s), {len(brief['dropped'])} dropped, "
                   f"{len(gaps)} gap(s) open, {len(brief['sources'])} source(s) read ({len(uncited)} not cited)")
        return update | {"gaps": gaps, "report_body": body, "queries": [], "status": DONE, "result": summary}

    async def reflect(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Write process lessons after a run that did not go straight through (G4)."""
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "Reflect"})
        branches = list((state.get("branches") or {}).values())
        claims = state.get("claims") or []
        unfinished = [b for b in branches if b["status"] != "done"]
        gaps = state.get("gaps") or []
        eventful = bool(unfinished)
        events = await bus.history(thread_id) if calls.reviewed(thread_id, eventful) else []
        facts = [
            *calls.run_facts(state, events, str(state.get("status"))),
            f"Research branches: {len(branches)} in {state.get('research_round', 1)} round(s); "
            f"{len(unfinished)} did not finish",
            f"Claims: {sum(c['verified'] for c in claims)} verified, {sum(c['dropped'] for c in claims)} dropped",
            f"Sources read: {len(state.get('sources') or {})}",
            f"Questions left open: {len(gaps)}",
        ]
        return await calls.reflect(state, thread_id, facts, eventful, "researcher")

    def after_synthesis(state: AgentState) -> Any:
        if state.get("status") == DONE:
            return "Reflect"
        return fan_out(state)

    # --- routing -----------------------------------------------------------

    def after_branches(state: Any, config: RunnableConfig) -> str:
        return "Monitor" if runtime.meta_for(_thread_id(config))["monitor"] else "VerifyCitations"

    def after_monitor(state: AgentState) -> str:
        return "VerifyCitations" if state.get("status") == RUNNING else END

    def after_verify(state: AgentState) -> str:
        return "SynthesizeReport" if state.get("status") == RUNNING else END

    graph = StateGraph(AgentState)
    graph.add_node("RecallMemory", traced("RecallMemory", recall_memory))
    graph.add_node("PlanQueries", traced("PlanQueries", plan_queries))
    graph.add_node("ParallelResearch", traced("ParallelResearch", research_branch))  # type: ignore[arg-type]
    graph.add_node("VerifyCitations", traced("VerifyCitations", verify_citations))
    graph.add_node("SynthesizeReport", traced("SynthesizeReport", synthesize_report))
    graph.add_edge(START, "RecallMemory")
    graph.add_edge("RecallMemory", "PlanQueries")
    graph.add_conditional_edges("PlanQueries", fan_out, ["ParallelResearch", END])
    if monitored:
        graph.add_node("Monitor", traced("Monitor", monitor))
        graph.add_conditional_edges("ParallelResearch", after_branches, ["Monitor", "VerifyCitations"])
        graph.add_conditional_edges("Monitor", after_monitor, ["VerifyCitations", END])
    else:
        graph.add_edge("ParallelResearch", "VerifyCitations")
    graph.add_conditional_edges("VerifyCitations", after_verify, ["SynthesizeReport", END])
    # After synthesis: the extra round's branches, or the end.
    graph.add_node("Reflect", traced("Reflect", reflect))
    graph.add_conditional_edges("SynthesizeReport", after_synthesis, ["ParallelResearch", "Reflect", END])
    graph.add_edge("Reflect", END)
    return graph.compile(checkpointer=checkpointer)
