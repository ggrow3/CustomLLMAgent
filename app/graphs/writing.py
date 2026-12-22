"""The Writing graph (`phase-08.md`).

    RecallMemory -> Outline -> Draft -> CritiqueAndEdit -> Monitor -> SaveDraft -> Reflect

Every version of the draft is a file (`v1.md`, `v2.md`, ...) in the thread's
drafts directory, written by the graph through `app.drafts.Drafts`. The
writer has read-only tools. The critic judges against the style and the
brief only, and may send a draft back at most MAX_REVISIONS times.

A user's own edit or note enters at CritiqueAndEdit as user input: it is
trusted, and it does not set the taint flag.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.agents.writing import (
    build_critic,
    build_outliner,
    build_writer,
    critic_prompt,
    draft_prompt,
    outline_prompt,
    parse_critique,
    revise_prompt,
    user_revise_prompt,
)
from app.config import ConfigError
from app.drafts import Drafts, word_count
from app.graphs.coding import DONE, RUNNING, Runtime, _thread_id
from app.graphs.common import HandoffError, brief_text, limit_status, model_calls, read_brief
from app.llm_factory import Budget, role_prefill
from app.policy import system_prompt
from app.telemetry import traced
from app.state import AgentState, check_history_schema
from app.styles import check_style, pick_style
from app.tools.writing import WritingDeps

REFUSED = "refused"


def build_writing_graph(runtime: Runtime, checkpointer: BaseCheckpointSaver | None = None):
    bus = runtime.bus
    calls = model_calls(runtime)
    # With `off` the graph has no Monitor node; a run can also switch it off for itself.
    monitored = runtime.settings.metacognition != "off"

    def drafts_for(thread_id: str) -> Drafts:
        return Drafts(runtime.paths(thread_id).drafts)

    def style_for(state: AgentState):
        return pick_style(runtime.settings.styles_file, state.get("style"))

    async def write_with(state: AgentState, thread_id: str, prompt: str, budgets: list[Budget],
                         box: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
        """One writer call. The context message (memories, lessons, a brief) precedes the prompt."""
        limits = runtime.limits_for(thread_id)
        policy = runtime.policy_for(thread_id)

        async def emit(type_: str, data: dict[str, Any]) -> None:
            await bus.emit(thread_id, type_, data)  # type: ignore[arg-type]

        deps = WritingDeps(drafts=drafts_for(thread_id), references=runtime.settings.references_dir,
                           limit=limits.tool_output_limit, emit=emit)
        return await calls.run_role(
            state, thread_id, "writer",
            lambda model: build_writer(model, policy, limits.max_tool_retries,
                                       with_tools=role_prefill(model.budget.endpoint, "writer") is None),
            prompt, budgets=budgets, box=box, deps=deps, history=calls.head(state, system_prompt("writer", policy)))

    async def save_version(state: AgentState, thread_id: str, text: str, record: dict[str, Any]) -> list[dict[str, Any]]:
        """Write the next version file and report it. Returns the new list of versions."""
        versions = list(state.get("drafts") or [])
        number = len(versions) + 1
        drafts = drafts_for(thread_id)
        await asyncio.to_thread(drafts.write, number, text)
        entry = {"version": number, "file": drafts.name(number), "words": word_count(text), "at": time.time(),
                 **record}
        await bus.emit(thread_id, "draft", entry)
        return [*versions, entry]

    def refused_update(refused: dict[str, Any], what: str) -> dict[str, Any]:
        # The reply is kept as it was given; nothing is put in its place.
        return {"status": REFUSED,
                "result": f"no model would {what}. The last reply, exactly as {refused['model']} gave it:\n\n"
                          + refused["text"]}

    def finish(update: dict[str, Any], state: AgentState, role: str, budgets: list[Budget], box: dict[str, Any],
               ) -> dict[str, Any]:
        if box.get("messages"):
            update["histories"] = calls.next_history(state, role, box["messages"])
        return update | calls.spend(budgets) | calls.moved(state, role, box)

    # --- nodes -------------------------------------------------------------

    async def recall_memory(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "RecallMemory"})
        check_history_schema(state.get("history_schema"))
        try:
            style = style_for(state)
            update = await calls.recall(state, thread_id)
        except (HandoffError, ConfigError) as exc:
            return {"status": "handoff_failed" if isinstance(exc, HandoffError) else "config_error",
                    "result": str(exc)}
        return update | {"style": style.name}

    async def outline(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "Outline"})
        limits = runtime.limits_for(thread_id)
        policy = runtime.policy_for(thread_id)
        budgets: list[Budget] = []
        box: dict[str, Any] = {}
        update: dict[str, Any] = {}
        try:
            plan, refused = await calls.run_role(
                state, thread_id, "outliner", lambda model: build_outliner(model, policy, limits.max_tool_retries),
                outline_prompt(state["task"], style_for(state).spec()), budgets=budgets, box=box,
                history=calls.head(state, system_prompt("outliner", policy)))
            if refused is not None:
                # Without an outline the writer works from the brief alone.
                await bus.emit(thread_id, "control", {
                    "action": "no outline",
                    "detail": f"the model {refused['model']} refused ({refused['reason']}); "
                              "the piece is written from the brief alone"})
                update["outline"] = []
            else:
                update["outline"] = list(plan.steps)
                update["plan"] = list(plan.steps)
                await bus.emit(thread_id, "outline", {"points": list(plan.steps)})
        except Exception as exc:  # noqa: BLE001 - a limit becomes a status; anything else goes up
            status = limit_status(exc)
            if status is None:
                raise
            update |= {"status": status, "result": str(exc)}
        return finish(update, state, "outliner", budgets, box)

    async def draft(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "Draft"})
        budgets: list[Budget] = []
        box: dict[str, Any] = {}
        update: dict[str, Any] = {}
        try:
            text, refused = await write_with(
                state, thread_id, draft_prompt(state["task"], style_for(state).spec(), state.get("outline") or []),
                budgets, box)
            if refused is not None:
                update |= refused_update(refused, "write the piece")
            else:
                update["drafts"] = await save_version(
                    state, thread_id, str(text), {"author": "writer", "reason": "first draft"})
                update["needs_critique"] = True
        except Exception as exc:  # noqa: BLE001
            status = limit_status(exc)
            if status is None:
                raise
            update |= {"status": status, "result": str(exc)}
        return finish(update, state, "writer", budgets, box)

    async def critique_and_edit(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Judge the latest version and, when it falls short, have the writer revise it.

        When the user has edited the draft or left a note, that comes first:
        the writer revises with the user's input and the critic is not asked.
        """
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "CritiqueAndEdit"})
        limits = runtime.limits_for(thread_id)
        policy = runtime.policy_for(thread_id)
        style = style_for(state)
        drafts = drafts_for(thread_id)
        versions = list(state.get("drafts") or [])
        current = versions[-1]["version"]
        text = await asyncio.to_thread(drafts.read, current)
        budgets: list[Budget] = []
        box: dict[str, Any] = {}
        update: dict[str, Any] = {}

        asked = state.get("user_input")
        if asked:
            update |= {"user_input": None, "needs_critique": False}
            note = asked.get("note")
            if not note:
                # An edit with no note: the user's version stands as the current draft.
                return update
            try:
                revised, refused = await write_with(
                    state, thread_id,
                    user_revise_prompt(state["task"], style.spec(), current, text, bool(asked.get("edited")), note),
                    budgets, box)
                if refused is not None:
                    update |= refused_update(refused, "revise the piece")
                else:
                    update["drafts"] = await save_version(state, thread_id, str(revised), {
                        "author": "writer", "reason": "user note", "note": note, "revises": current})
            except Exception as exc:  # noqa: BLE001
                status = limit_status(exc)
                if status is None:
                    raise
                update |= {"status": status, "result": str(exc)}
            return finish(update, state, "writer", budgets, box)

        critiques = list(state.get("critiques") or [])
        checks = check_style(style, text)
        handed_over = None
        if state.get("from_thread"):
            brief = await asyncio.to_thread(
                read_brief, runtime.settings.data_dir, runtime.user_of(thread_id), state["from_thread"])
            handed_over = brief_text(brief)
        verdict: str | None = None
        issues: list[str] = []
        critic_note = None
        try:
            reply, refused = await calls.run_role(
                state, thread_id, "critic", lambda model: build_critic(model, policy, limits.max_tool_retries),
                critic_prompt(style.spec(), state["task"], handed_over, text), budgets=budgets, box=box)
            if refused is not None:
                critic_note = f"the critic model {refused['model']} refused; only the checks made in code apply"
            else:
                verdict, issues = parse_critique(str(reply))
                if verdict is None:
                    critic_note = "the critic gave no verdict; only the checks made in code apply"
        except Exception as exc:  # noqa: BLE001
            status = limit_status(exc)
            if status is None:
                raise
            update |= {"status": status, "result": str(exc)}
            return finish(update, state, "critic", budgets, box)
        update = finish(update, state, "critic", budgets, box)

        failed = [c["detail"] for c in checks if not c["ok"]]
        if verdict == "accept":
            issues = []  # an accepted draft is not sent back for the critic's remarks
        outstanding = [*failed, *issues]
        final_verdict = "revise" if outstanding else "accept"
        done = state.get("revisions", 0)
        guard = bool(outstanding) and done >= limits.max_revisions
        entry = {"of": current, "verdict": final_verdict, "critic_verdict": verdict, "issues": issues,
                 "checks": checks, "guard": guard, "revision": done, "max_revisions": limits.max_revisions,
                 "note": critic_note, "at": time.time()}
        await bus.emit(thread_id, "critique", entry)
        update["critiques"] = [*critiques, entry]
        if not outstanding or guard:
            # Accepted, or the revision limit is reached: what is still open is kept on record.
            return update | {"needs_critique": False}

        w_budgets: list[Budget] = []
        w_box: dict[str, Any] = {}
        # Positions and counts moved by the critic's call are carried into the writer's.
        merged = {**state, **{k: update[k] for k in ("ladder_position",) if k in update}}
        try:
            revised, refused = await write_with(
                merged, thread_id,
                revise_prompt(state["task"], style.spec(), state.get("outline") or [], current, text, outstanding),
                w_budgets, w_box)
            spent = calls.spend(w_budgets)
            update["step_count"] = update.get("step_count", 0) + spent["step_count"]
            update["cost"] = _add_cost(update.get("cost"), spent["cost"])
            update["refusal_counts"] = _add_tallies(update.get("refusal_counts"), spent["refusal_counts"])
            moved = calls.moved(merged, "writer", w_box)
            if moved:
                update["reroutes"] = update.get("reroutes", 0) + moved["reroutes"]
                update["ladder_position"] = moved["ladder_position"]
            if w_box.get("messages"):
                update["histories"] = {**update.get("histories", {}),
                                       **calls.next_history(state, "writer", w_box["messages"])}
            if refused is not None:
                return update | refused_update(refused, "revise the piece")
            update["drafts"] = await save_version(state, thread_id, str(revised), {
                "author": "writer", "reason": "critique", "critique": len(critiques), "revises": current})
            return update | {"revisions": 1, "needs_critique": True}
        except Exception as exc:  # noqa: BLE001
            status = limit_status(exc)
            if status is None:
                raise
            spent = calls.spend(w_budgets)
            update["step_count"] = update.get("step_count", 0) + spent["step_count"]
            update["cost"] = _add_cost(update.get("cost"), spent["cost"])
            return update | {"status": status, "result": str(exc)}

    async def monitor(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """After each revision. Deterministic; no model call (`metacognition.md` G2)."""
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "Monitor"})
        limits = runtime.limits_for(thread_id)
        versions = state.get("drafts") or []
        critiques = state.get("critiques") or []
        last = critiques[-1] if critiques else None
        drafts = drafts_for(thread_id)
        same = False
        if len(versions) >= 2 and versions[-1]["author"] == "writer":
            newest, before = await asyncio.gather(
                asyncio.to_thread(drafts.read, versions[-1]["version"]),
                asyncio.to_thread(drafts.read, versions[-2]["version"]))
            same = newest.strip() == before.strip()
        open_issues = len(last["issues"]) + sum(not c["ok"] for c in last["checks"]) if last else 0
        signals = [
            {"name": "revision_limit", "fired": bool(last and last["guard"]), "value": state.get("revisions", 0),
             "limit": limits.max_revisions,
             "detail": (f"the revision limit ({limits.max_revisions}) is reached with {open_issues} issue(s) open"
                        if last and last["guard"] else "the revision limit is not reached")},
            {"name": "revision_unchanged", "fired": same, "value": int(same), "limit": 1,
             "detail": "the revision is the same text as the version before it" if same
                       else "the revision changed the text"},
            {"name": "critic_unavailable", "fired": bool(last and last.get("note")), "value": int(bool(last and last.get("note"))),
             "limit": 1, "detail": (last or {}).get("note") or "the critic gave a verdict"},
        ]
        again = bool(state.get("needs_critique")) and not same
        verdict = {
            "decision": "continue", "signals": signals, "findings": [s["detail"] for s in signals if s["fired"]],
            "reason": ("the new version goes back to the critic" if again else
                       "the revision changed nothing, so the loop ends" if same and state.get("needs_critique") else
                       "the revision limit ends the loop; open issues are kept on record" if last and last["guard"]
                       else "the draft is saved"),
            "replans": state.get("replans", 0), "max_replans": limits.max_replans,
            "reroutes": state.get("reroutes", 0), "max_reroutes": limits.max_reroutes,
        }
        await bus.emit(thread_id, "monitor", verdict)
        update: dict[str, Any] = {"monitor_decision": "continue"}
        if same and state.get("needs_critique"):
            update["needs_critique"] = False
        return update

    async def save_draft(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "SaveDraft"})
        versions = state.get("drafts") or []
        final = versions[-1]
        critiques = state.get("critiques") or []
        judged = [c for c in critiques if c["of"] == final["version"]]
        open_issues: list[str] = []
        if judged and judged[-1]["verdict"] == "revise":
            open_issues = [*[c["detail"] for c in judged[-1]["checks"] if not c["ok"]], *judged[-1]["issues"]]
        await bus.emit(thread_id, "saved", {
            "version": final["version"], "file": final["file"], "words": final["words"],
            "versions": len(versions), "open_issues": open_issues, "style": state.get("style")})
        summary = f"{final['file']}: {final['words']} words, version {final['version']} of {len(versions)}"
        if open_issues:
            summary += f"; {len(open_issues)} issue(s) still open when the revision limit was reached: " \
                       + "; ".join(open_issues)
        return {"status": DONE, "result": summary}

    async def reflect(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = _thread_id(config)
        await bus.emit(thread_id, "node", {"name": "Reflect"})
        critiques = state.get("critiques") or []
        guard = any(c["guard"] for c in critiques)
        eventful = guard
        events = await bus.history(thread_id) if calls.reviewed(thread_id, eventful) else []
        facts = [
            *calls.run_facts(state, events, str(state.get("status"))),
            f"Style: {state.get('style')}",
            f"Draft versions: {len(state.get('drafts') or [])}",
            f"Revisions asked for by the critic: {state.get('revisions', 0)} "
            f"(limit {runtime.limits_for(thread_id).max_revisions})",
            f"Revision limit reached with issues open: {'yes' if guard else 'no'}",
            "Checks that failed on the last judged version: "
            + (", ".join(c["name"] for c in critiques[-1]["checks"] if not c["ok"]) or "none" if critiques else "none"),
        ]
        return await calls.reflect(state, thread_id, facts, eventful, "writer")

    # --- routing -----------------------------------------------------------

    def running(target: str):
        return lambda state: target if state.get("status") == RUNNING else END

    def after_revision(state: AgentState) -> str:
        if state.get("status") != RUNNING:
            return END
        return "CritiqueAndEdit" if state.get("needs_critique") else "SaveDraft"

    def after_critique(state: AgentState, config: RunnableConfig) -> str:
        if state.get("status") != RUNNING:
            return END
        return "Monitor" if runtime.meta_for(_thread_id(config))["monitor"] else after_revision(state)

    graph = StateGraph(AgentState)
    graph.add_node("RecallMemory", traced("RecallMemory", recall_memory))
    graph.add_node("Outline", traced("Outline", outline))
    graph.add_node("Draft", traced("Draft", draft))
    graph.add_node("CritiqueAndEdit", traced("CritiqueAndEdit", critique_and_edit))
    graph.add_node("SaveDraft", traced("SaveDraft", save_draft))
    graph.add_node("Reflect", traced("Reflect", reflect))
    graph.add_edge(START, "RecallMemory")
    graph.add_conditional_edges("RecallMemory", running("Outline"), ["Outline", END])
    graph.add_conditional_edges("Outline", running("Draft"), ["Draft", END])
    graph.add_conditional_edges("Draft", running("CritiqueAndEdit"), ["CritiqueAndEdit", END])
    if monitored:
        graph.add_node("Monitor", traced("Monitor", monitor))
        graph.add_conditional_edges(
            "CritiqueAndEdit", after_critique, ["Monitor", "CritiqueAndEdit", "SaveDraft", END])
        graph.add_conditional_edges("Monitor", after_revision, ["CritiqueAndEdit", "SaveDraft", END])
    else:
        graph.add_conditional_edges("CritiqueAndEdit", after_revision, ["CritiqueAndEdit", "SaveDraft", END])
    graph.add_edge("SaveDraft", "Reflect")
    graph.add_edge("Reflect", END)
    return graph.compile(checkpointer=checkpointer)


def _add_cost(a: dict[str, Any] | None, b: dict[str, Any]) -> dict[str, Any]:
    from app.state import empty_cost, sum_cost

    return sum_cost(a or empty_cost(), b)


def _add_tallies(a: dict[str, Any] | None, b: dict[str, Any]) -> dict[str, Any]:
    from app import refusal

    return refusal.sum_tallies(a or {}, b)
