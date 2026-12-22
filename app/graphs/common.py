"""What every graph needs around a model call: the budget (step limit, cost
cap, context check), the refusal detector, and the sums a node returns.

These were written for the Coding graph and are shared with the Research graph,
so that both run under exactly the same guards.
"""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, SystemPromptPart, UserPromptPart

from app import memory, refusal
from app import metacognition as meta
from app.tools.files import wrap_untrusted
from app.llm_factory import Budget, model_judge
from app.state import AgentState, empty_cost, history_revision, pack_history, sum_cost


class RateLimited(refusal.Refused):
    """A model answered 429 until the retries ran out. The step moves to the
    next model of the role's ladder, like a refusal, but nothing was refused:
    it is reported as a rotation and does not use up a reroute."""

    def __init__(self, info: dict[str, Any], error: Exception) -> None:
        super().__init__(info)
        self.error = error


def model_calls(runtime: Any) -> SimpleNamespace:
    """The helpers, bound to one runtime."""
    bus = runtime.bus

    def ladder(state: AgentState, role: str | None) -> list[Any]:
        """The role's models in the thread's mix: (endpoint, model), the role's own first."""
        return runtime.ladder(role, state.get("mix"))

    def position(state: AgentState, role: str) -> int:
        """Where the role is on its ladder. It moves on a reroute and stays there."""
        return min((state.get("ladder_position") or {}).get(role, 0), len(ladder(state, role)) - 1)

    def detector_for(thread_id: str) -> refusal.Detector:
        if runtime.judge_model is None:
            return refusal.Detector()  # weakening: not checked
        judged = runtime.settings.judge

        async def record(tokens_in: int, tokens_out: int, duration: float, text: str) -> None:
            # The judge is local by construction, so its calls carry no charge; they are still counted.
            await bus.emit(thread_id, "model_call", {
                "call": None, "role": "judge", "model": judged.model if judged else "judge",
                "host": judged.host if judged else "127.0.0.1", "tokens_in": tokens_in, "tokens_out": tokens_out,
                "cost_state": "local", "cost_usd": None, "duration": duration, "text": text,
            })

        return refusal.Detector(model_judge(runtime.judge_model, record))

    async def budget_for(
        state: AgentState, thread_id: str, role: str, pos: int, reroutes_so_far: Any = lambda: 0,
        tag: dict[str, Any] | None = None, peers: list[Budget] | None = None, as_role: str | None = None,
    ) -> Budget:
        """`as_role`: the name the calls are recorded under, when it is not the role whose model is used."""
        tag = tag or {}
        endpoint = ladder(state, role)[pos][0]
        ladder_role, role = role, as_role or role
        detector = detector_for(thread_id)

        async def notify(type_: str, data: dict[str, Any]) -> None:
            await bus.emit(thread_id, type_, {**data, **tag})  # type: ignore[arg-type]

        async def rate_limited(exc: Exception) -> None:
            raise RateLimited({
                "role": role, "call": None, "model": endpoint.model, "host": endpoint.host,
                "verdict": refusal.NONE, "rules": [], "reason": "the endpoint answered 429 (rate limited)",
                "weakening": None, "text": "", "trigger": "rate_limit", "position": pos, "response": None,
            }, exc) from exc

        async def emit(data: dict[str, Any]) -> None:
            await bus.emit(thread_id, "model_call", {**data, **tag})

        # The cap counts what the thread really spent. State can be rewound;
        # the record of model calls cannot.
        spent = (state.get("cost") or {}).get("usd", 0.0)
        if runtime.threads is not None:
            # Parallel budgets on this thread are counted through `peers`; what
            # they have already reported is not counted a second time here.
            reported = sum(peer.cost_delta["usd"] for peer in peers or [])
            spent = max(spent, (await runtime.threads.spent(thread_id))["usd"] - reported)

        async def emit_live(type_: str, data: dict[str, Any]) -> None:
            await bus.publish(thread_id, type_, data)  # type: ignore[arg-type]

        async def emit_error(data: dict[str, Any]) -> None:
            await bus.emit(thread_id, "model_error", {**data, **tag})

        async def store(call: str, fields: dict[str, Any]) -> None:
            await bus.save_payload(thread_id, call, **fields)

        async def classify(messages: list[Any], response: Any) -> dict[str, Any]:
            text, tool_calls = refusal.response_parts(response)
            return await detector.classify(
                text, tool_calls=tool_calls, request=refusal.last_request_text(messages))

        budget = Budget(
            emit_error=emit_error,
            store=store,
            endpoint=endpoint,
            limits_fn=lambda: runtime.limits_for(thread_id),
            emit_live=emit_live,
            role=role,
            steps_before=state.get("step_count", 0),
            spent_before=spent,
            emit=emit,
            classify=classify,
            peers=peers,
            notify=notify,
            retries=runtime.settings.rate_limit_retries,
            backoff=runtime.settings.rate_limit_backoff,
            rate_limited=rate_limited,
        )
        if runtime.sleep is not None:
            budget.sleep = runtime.sleep
        if peers is not None:
            peers.append(budget)
        key = f"{role}|{endpoint.model}"

        async def on_verdict(found: dict[str, Any], response: Any, call: dict[str, Any]) -> None:
            """Count the verdict, report a refusal, and set the reply aside when it is to be retried."""
            mine = budget.refusals.setdefault(key, refusal.empty_tally())
            mine["calls"] += 1
            verdict = found["verdict"]
            if verdict == refusal.NONE:
                return
            mine[verdict] += 1
            before = (state.get("refusal_counts") or {}).get(key) or refusal.empty_tally()
            soft, calls = before["soft"] + mine["soft"], before["calls"] + mine["calls"]
            tolerance = runtime.settings.tolerance_for(role)
            trigger = None
            if verdict == refusal.HARD:
                trigger = "hard"
            elif refusal.soft_rate_exceeded(soft, calls, tolerance):
                trigger = "soft_rate"
            limits = runtime.limits_for(thread_id)
            done = state.get("reroutes", 0) + reroutes_so_far()
            can_reroute = pos + 1 < len(ladder(state, ladder_role)) and done < limits.max_reroutes
            # A hard refusal is never passed on as a result. A reply with an
            # unrequested disclaimer still holds the work: it is set aside
            # only when another model can be tried.
            discarded = trigger == "hard" or (trigger == "soft_rate" and can_reroute)
            text, _ = refusal.response_parts(response)
            info = {
                "role": role, "call": call.get("call"), "model": endpoint.model, "host": endpoint.host,
                "verdict": verdict, "rules": found["rules"], "reason": found["reason"],
                "weakening": found["weakening"], "text": text, "trigger": trigger, "position": pos,
            }
            await bus.emit(thread_id, "refusal", {
                **tag, **info, "discarded": discarded, "soft": soft, "calls": calls, "tolerance": tolerance,
                **{k: call.get(k) for k in ("tokens_in", "tokens_out", "cost_state", "cost_usd")},
            })
            if discarded:
                raw = ModelMessagesTypeAdapter.dump_python([response], mode="json")[0]
                raise refusal.Refused({**info, "response": raw})

        budget.on_verdict = on_verdict
        return budget

    def compactor(state: AgentState, thread_id: str, budgets: list[Budget], base: int,
                  tag: dict[str, Any] | None = None, peers: list[Budget] | None = None) -> SimpleNamespace:
        """Summarisation for one node (`architecture.md` A11): `.track`, `.use(budget, role, pos)`, `.caps`.

        The summary is written by the model that is active for the role, in
        calls of their own: role `summariser`, under the same limits and the
        same cost cap as every other call, and counted in the node's spend.
        """
        from pydantic_ai.direct import model_request
        from pydantic_ai.messages import ModelRequest, SystemPromptPart, UserPromptPart

        from app.llm_factory import GuardedModel, estimate_tokens, response_text
        from app.middleware import compaction
        from app.telemetry import note_compaction

        track = compaction.Track(base=base)
        now: dict[str, Any] = {}

        def use(budget: Budget, role: str, pos: int) -> None:
            now.update(budget=budget, role=role, pos=pos)

        async def summarise(text: str) -> str | None:
            role, pos = now["role"], now["pos"]
            budget = await budget_for(state, thread_id, role, pos, tag=tag, peers=peers, as_role="summariser")
            # The node's own calls so far count towards the step limit of this one.
            budget.steps_before += sum(b.step_delta for b in budgets)
            verdicts: list[str] = []

            async def on_verdict(found: dict[str, Any], response: Any, call: dict[str, Any]) -> None:
                verdicts.append(found["verdict"])

            budget.on_verdict = on_verdict
            budgets.append(budget)
            now["call"] = None
            response = await model_request(GuardedModel(ladder(state, role)[pos][1], budget), [ModelRequest(parts=[
                SystemPromptPart(content=compaction.SUMMARISER_SYSTEM), UserPromptPart(content=text)])])
            now["call"] = budget.current_call
            if any(verdict != refusal.NONE for verdict in verdicts):
                return None  # a refusal or a hedged reply is not a neutral summary
            return response_text(response)

        async def report(outcome: Any) -> None:
            endpoint = now["budget"].endpoint
            data = {**(tag or {}), **outcome.data(), "role": now["role"], "model": endpoint.model,
                    "host": endpoint.host, "call": now.get("call")}
            note_compaction(data)
            await bus.emit(thread_id, "compaction", data)

        capability = compaction.make_capability(
            track=track, window=lambda: now["budget"].endpoint.context_window, summarise=summarise,
            estimate=estimate_tokens, report=report)
        return SimpleNamespace(track=track, use=use, caps=[capability])

    def next_history(state: AgentState, key: str, messages: list[Any]) -> dict[str, str]:
        revision = history_revision((state.get("histories") or {}).get(key))
        return {key: pack_history(messages, revision + 1)}

    def spend(budgets: list[Budget]) -> dict[str, Any]:
        """What a node's model calls added up to, across every model it tried."""
        cost, tallies = empty_cost(), {}
        for budget in budgets:
            cost = sum_cost(cost, budget.cost_delta)
            tallies = refusal.sum_tallies(tallies, budget.refusals)
        return {"step_count": sum(b.step_delta for b in budgets), "cost": cost, "refusal_counts": tallies}

    async def run_role(
        state: AgentState, thread_id: str, role: str, make: Any, prompt: str, *,
        budgets: list[Budget], box: dict[str, Any], deps: Any = None,
        tag: dict[str, Any] | None = None, peers: list[Budget] | None = None,
        history: list[Any] | None = None,
    ) -> tuple[Any, dict[str, Any] | None]:
        """Run one agent to its answer. On a refusal the same step moves to the next
        ladder model (`models-and-content.md` M5), inline in every metacognition mode.

        Returns (output, None), or (None, the refusal) when no model is left.
        `box` collects the messages and the number of reroutes, also when a limit ends the run.
        `history` is the conversation so far; the prompt is added to it.
        """
        from pydantic_ai import capture_run_messages

        from app.llm_factory import GuardedModel, stream_handler

        pos = position(state, role)
        start = list(history or [])
        box.setdefault("messages", start)
        box.setdefault("reroutes", 0)
        sent = False  # has the prompt reached the conversation?
        compact = compactor(state, thread_id, budgets, len(start), tag=tag, peers=peers)
        track = box["track"] = compact.track
        while True:
            budget = await budget_for(state, thread_id, role, pos, lambda: box["reroutes"], tag=tag, peers=peers)
            budgets.append(budget)
            compact.use(budget, role, pos)
            agent = make(GuardedModel(ladder(state, role)[pos][1], budget))
            messages = box["messages"]
            try:
                with capture_run_messages() as captured:
                    before = track.compacted
                    try:
                        result = await agent.run(
                            None if sent else prompt, message_history=messages or None, deps=deps,
                            event_stream_handler=stream_handler(budget), capabilities=compact.caps)
                    except Exception:
                        if len(captured) > len(messages) or track.compacted > before:
                            box["messages"] = list(captured)
                        raise
                box["messages"] = result.all_messages()
                return result.output, None
            except Exception as exc:  # noqa: BLE001 - a refusal is handled; anything else goes up
                refused = _find(exc, refusal.Refused)
                if refused is None:
                    box["messages"] = _drop_empty(box["messages"])
                    raise
                info = refused.info
                rungs = ladder(state, role)
                if isinstance(refused, RateLimited):
                    # Nothing was said, so nothing leaves the conversation.
                    box["messages"] = _drop_empty(box["messages"])
                    sent = track.grew(box["messages"])
                    if pos + 1 >= len(rungs):
                        raise refused.error  # no other model: the rate limit ends the step
                    await rotate(thread_id, role, info, rungs[pos + 1][0], pos + 1, tag)
                    pos += 1
                    box["position"] = pos
                    continue
                # The reply that was set aside leaves the conversation; tool
                # results before it stay, so nothing is done twice.
                box["messages"] = _drop_reply(_drop_empty(box["messages"]))
                sent = track.grew(box["messages"])
                limits = runtime.limits_for(thread_id)
                done = state.get("reroutes", 0) + box["reroutes"]
                if pos + 1 >= len(rungs) or done >= limits.max_reroutes:
                    return None, info
                target = rungs[pos + 1][0]
                box["reroutes"] += 1
                await bus.emit(thread_id, "reroute", {
                    **(tag or {}), "role": role, "call": info["call"], "verdict": info["verdict"],
                    "trigger": info["trigger"], "from_model": info["model"], "from_host": info["host"],
                    "to_model": target.model, "to_host": target.host, "position": pos + 1,
                    "reroutes": done + 1, "max_reroutes": limits.max_reroutes,
                })
                pos += 1
                box["position"] = pos

    async def rotate(thread_id: str, role: str, info: dict[str, Any], target: Any, position_: int,
                     tag: dict[str, Any] | None = None) -> None:
        """Report that a rate-limited step moves to the next model of its ladder."""
        await bus.emit(thread_id, "rotation", {
            **(tag or {}), "role": role, "from_model": info["model"], "from_host": info["host"],
            "to_model": target.model, "to_host": target.host, "position": position_,
            "reason": "rate limit (429) outlasted the retries"})

    def moved(state: AgentState, role: str, box: dict[str, Any]) -> dict[str, Any]:
        """State changes from reroutes and rotations made by a node that runs alone."""
        update: dict[str, Any] = {}
        if box.get("reroutes"):
            update["reroutes"] = box["reroutes"]
        if "position" in box:
            update["ladder_position"] = {**(state.get("ladder_position") or {}), role: box["position"]}
        return update

    # --- RecallMemory: memories, lessons and a handed-over brief (A9, A12, G4) ---

    async def recall(state: AgentState, thread_id: str) -> dict[str, Any]:
        """Build the context message for this run, and taint the thread when what
        goes into it is untrusted: a memory saved by a tainted thread, or
        another thread's brief."""
        user = runtime.user_of(thread_id)
        mode = state.get("mode") or "coding"
        update: dict[str, Any] = {}
        sources: list[dict[str, Any]] = []
        found = {"items": [], "method": "lexical", "reembedded": 0, "note": None}
        lessons: list[dict[str, Any]] = []
        if runtime.memory is not None:
            found = await runtime.memory.recall(user, state["task"])
            lessons = await runtime.memory.lessons_for(user, mode)
        brief = None
        if state.get("from_thread"):
            brief = await asyncio.to_thread(read_brief, runtime.settings.data_dir, user, state["from_thread"])
            sources.append({"kind": "brief", "ref": state["from_thread"], "at": time.time()})
        for item in found["items"]:
            if item.get("tainted"):
                sources.append({"kind": "memory", "ref": item["id"], "at": time.time()})
        text = context_text(found["items"], lessons, brief)
        update["context"] = text
        if found["items"] or lessons or brief or found["note"] or found["reembedded"]:
            await bus.emit(thread_id, "recall", {
                "memories": [{k: item.get(k) for k in ("id", "text", "tainted", "score")} for item in found["items"]],
                "lessons": [{k: lesson.get(k) for k in ("id", "text", "mode", "model")} for lesson in lessons],
                "brief": ({"from_thread": brief["thread_id"], "claims": len(brief["claims"]), "gaps": len(brief["gaps"])}
                          if brief else None),
                "method": found["method"], "reembedded": found["reembedded"], "note": found["note"],
            })
        if brief:
            await bus.emit(thread_id, "handoff", {
                "from_thread": brief["thread_id"], "claims": len(brief["claims"]), "gaps": len(brief["gaps"]),
                "question": brief["question"], "untrusted": True})
        for source in sources:
            await bus.emit(thread_id, "taint", source)
        if sources:
            update |= {"tainted_by_untrusted": True, "taint_sources": sources}
        return update

    def head(state: AgentState, system_text: str) -> list[Any] | None:
        """The start of a conversation that carries the context message.

        Index 0 is the static system prompt, exactly as the agent would send
        it. The context (memories, lessons, a brief, the date) is a message of
        its own after it (A12), so the system prompt stays byte-identical.
        """
        context = state.get("context")
        if not context:
            return None
        return [ModelRequest(parts=[SystemPromptPart(content=system_text), UserPromptPart(content=context)])]

    # --- Reflect: process lessons from run metadata only (G4) -----------------

    def reviewed(thread_id: str, eventful: bool) -> bool:
        """Will anything look back at this run? Lessons do after an eventful one; a retrospective always does."""
        return eventful or runtime.meta_for(thread_id)["retrospective"]

    async def reflect(state: AgentState, thread_id: str, facts: list[str], eventful: bool, model_role: str,
                      ) -> dict[str, Any]:
        """Look back at a run: lessons after one that did not go straight through (G4),
        and a retrospective after any run that asked for one (G7).

        Both agents are given `facts`: counts, statuses and the Monitor's
        decisions. Neither is given the task, a tool result, a page, a brief
        or a draft, so neither can carry untrusted content.
        """
        features = runtime.meta_for(thread_id)
        budgets: list[Budget] = []
        # Two calls in one node are counted together against the limits.
        together: list[Budget] | None = [] if features["retrospective"] else None
        update: dict[str, Any] = {}

        def take(changes: dict[str, Any]) -> None:
            if "reroutes" in changes:
                changes["reroutes"] += update.get("reroutes", 0)
            if "ladder_position" in changes:
                changes["ladder_position"] = {**update.get("ladder_position", {}), **changes["ladder_position"]}
            update.update(changes)

        if runtime.memory is not None and features["lessons"] and eventful:
            take(await write_lessons(state, thread_id, facts, model_role, budgets, together))
        if features["retrospective"]:
            take(await retrospect({**state, **update}, thread_id, facts, budgets, together))
        if budgets:
            update |= spend(budgets)
        return update

    async def retrospect(state: AgentState, thread_id: str, facts: list[str], budgets: list[Budget],
                         together: list[Budget] | None) -> dict[str, Any]:
        """One call: what worked, what did not, what to do differently. Shown with the result, not stored as memory."""
        from app.agents.reflection import build_retrospector

        limits = runtime.limits_for(thread_id)
        box: dict[str, Any] = {}
        prompt = "\n".join([*facts, *extra_facts(state)])
        try:
            output, refused = await run_role(
                state, thread_id, "retrospector",
                lambda model: build_retrospector(model, runtime.policy_for(thread_id), limits.max_tool_retries),
                prompt, budgets=budgets, box=box, peers=together)
        except Exception as exc:  # noqa: BLE001 - a limit means no retrospective; anything else goes up
            if limit_status(exc) is None:
                raise
            await bus.emit(thread_id, "control", {"action": "retrospective skipped", "detail": str(exc)})
            return {}
        update = moved(state, "retrospector", box)
        if refused is not None:
            await bus.emit(thread_id, "control", {
                "action": "retrospective skipped", "detail": f"the model {refused['model']} declined to review"})
            return update
        said = str(output).strip()[:meta.RETROSPECTIVE_LIMIT]
        if said:
            update["retrospective"] = said
            await bus.emit(thread_id, "retrospective", {"text": said, "model": budgets[-1].endpoint.model})
        return update

    def extra_facts(state: AgentState) -> list[str]:
        """What the per-run extras recorded, as counts only: the entries' own words are left out."""
        facts: list[str] = []
        for kind, label in (("assumption", "Assumptions"), ("unknown", "Unknowns")):
            entries = [entry for entry in state.get("ledger") or [] if entry["kind"] == kind]
            if entries:
                tally: dict[str, int] = {}
                for entry in entries:
                    tally[entry["status"]] = tally.get(entry["status"], 0) + 1
                facts.append(f"{label} in the plan: " + ", ".join(f"{n} {status}" for status, n in sorted(tally.items())))
        if state.get("expectations"):
            tally = meta.expectation_tally(state["expectations"])
            if tally["stated"] or tally["as_expected"] or tally["surprised"]:
                facts.append(f"Expectations stated before tool calls: {tally['stated']} of {tally['calls']}; "
                             f"results as expected: {tally['as_expected']}; surprises: {tally['surprised']}")
            else:
                # Not a failure of the work: there is nothing to compare.
                facts.append("Expectations: the executor was asked to state what it expected of each tool call "
                             "and did not, so no result could be compared with one")
        return facts

    async def write_lessons(state: AgentState, thread_id: str, facts: list[str], model_role: str,
                            budgets: list[Budget], together: list[Budget] | None) -> dict[str, Any]:
        from app.agents.reflection import build_reflector

        mode = state.get("mode") or "coding"
        limits = runtime.limits_for(thread_id)
        box: dict[str, Any] = {}
        update: dict[str, Any] = {}
        prompt = "\n".join(facts)
        try:
            output, refused = await run_role(
                state, thread_id, "reflector",
                lambda model: build_reflector(model, runtime.policy_for(thread_id), limits.max_tool_retries),
                prompt, budgets=budgets, box=box, peers=together)
        except Exception as exc:  # noqa: BLE001 - a limit means no reflection; anything else goes up
            if limit_status(exc) is None:
                raise
            await bus.emit(thread_id, "control", {"action": "reflection skipped", "detail": str(exc)})
            return {}
        update |= moved(state, "reflector", box)
        if refused is not None:
            await bus.emit(thread_id, "control", {
                "action": "reflection skipped", "detail": f"the model {refused['model']} declined to reflect"})
            return update
        model = ladder(state, model_role)[position(state, model_role)][0].model
        for text in memory.parse_lessons(str(output)):
            why = memory.lesson_rejection(text)
            if why:
                # Not stored, and said so: a lesson may not restrict what is discussed (M7).
                await bus.emit(thread_id, "lesson", {"text": text, "rejected": True, "reason": why, "mode": mode})
                continue
            saved = await runtime.memory.save_lesson(
                runtime.user_of(thread_id), text, mode=mode, model=model, thread_id=thread_id,
                outcome=state.get("status"))
            if saved is not None:
                await bus.emit(thread_id, "lesson", {"id": saved["id"], "text": text, "rejected": False,
                                                     "mode": mode, "model": model})
        return update

    def run_facts(state: AgentState, events: list[Any], outcome: str) -> list[str]:
        """Run metadata for the reflection agent: numbers, names and decisions, no content."""
        first = ladder(state, None)[0][0].model
        models = sorted({e.data["model"] for e in events if e.type == "model_call" and e.data.get("role") != "judge"})
        tools: dict[str, list[int]] = {}
        open_use: dict[str, str] = {}
        for e in events:
            if e.type == "tool_call":
                tools.setdefault(e.data["tool"], [0, 0])[0] += 1
            elif e.type == "tool_result" and e.data.get("failed"):
                tools.setdefault(e.data["tool"], [0, 0])[1] += 1
        del open_use
        facts = [
            f"Mode: {state.get('mode') or 'coding'}",
            f"Outcome: {outcome}",
            f"Models used: {', '.join(models) or first}",
            f"Model calls: {state.get('step_count', 0)}",
            f"Tool retries: {state.get('tool_retries', 0)}",
            f"Replans: {state.get('replans', 0)}",
            f"Reroutes after a refusal: {state.get('reroutes', 0)}",
        ]
        if tools:
            facts.append("Tool calls: " + ", ".join(
                f"{name} x{n}" + (f" ({failed} failed)" if failed else "") for name, (n, failed) in sorted(tools.items())))
        for key, tally in sorted((state.get("refusal_counts") or {}).items()):
            if tally.get("hard") or tally.get("soft"):
                facts.append(f"Refusals by {key.replace('|', ' on ')}: {tally.get('hard', 0)} hard, "
                             f"{tally.get('soft', 0)} soft, in {tally.get('calls', 0)} calls")
        for e in events:
            if e.type == "monitor":
                fired = [s["name"] for s in e.data.get("signals") or [] if s.get("fired")]
                facts.append(f"Monitor decision: {e.data.get('decision')}"
                             + (f" (signals: {', '.join(fired)})" if fired else ""))
        return facts

    return SimpleNamespace(position=position, detector_for=detector_for, budget_for=budget_for,
                           ladder=ladder, rotate=rotate, compactor=compactor,
                           next_history=next_history, spend=spend, run_role=run_role, moved=moved,
                           recall=recall, head=head, reflect=reflect, run_facts=run_facts,
                           reviewed=reviewed)


class HandoffError(Exception):
    """Another thread's brief could not be read."""


def read_brief(data_dir: Any, user_id: str, thread_id: str) -> dict[str, Any]:
    """Another thread's brief.json (`architecture.md` A13). Same user only. It is untrusted."""
    from app.workspace import ThreadPaths

    try:
        path = ThreadPaths(data_dir, user_id, thread_id).artifacts / "brief.json"
    except ValueError as exc:
        raise HandoffError(f"--from-thread: {exc}") from exc
    if not path.is_file():
        raise HandoffError(f"--from-thread: thread {thread_id!r} has no brief.json (only a finished research "
                           "run of this user has one)")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        claims = [c for c in raw.get("claims") or [] if isinstance(c, dict) and c.get("text")]
        return {"thread_id": thread_id, "question": str(raw.get("question") or ""), "claims": claims,
                "gaps": [str(g) for g in raw.get("gaps") or []]}
    except (ValueError, AttributeError) as exc:
        raise HandoffError(f"--from-thread: the brief of thread {thread_id!r} cannot be read: {exc}") from exc


def brief_text(brief: dict[str, Any]) -> str:
    """A brief as text for a prompt, inside untrusted tags: it was written from web pages."""
    from app.tools.web import inert

    lines = [f"Research brief from thread {brief['thread_id']}.", f"Question: {inert(brief['question'])}", "Claims:"]
    for n, claim in enumerate(brief["claims"], start=1):
        state = "verified against its source" if claim.get("verified") else "not verified"
        confidence = claim.get("confidence")
        shown = "" if confidence is None else f"; confidence {float(confidence):.2f}"
        source = inert(str(claim.get("source") or "no source"))
        lines.append(f"{n}. {inert(str(claim['text']))} (source: {source}; {state}{shown})")
    if not brief["claims"]:
        lines.append("(none)")
    if brief["gaps"]:
        lines += ["Open gaps:", *[f"- {inert(gap)}" for gap in brief["gaps"]]]
    return wrap_untrusted("\n".join(lines), f"brief from thread {brief['thread_id']}")


def context_text(memories: list[dict[str, Any]], lessons: list[dict[str, Any]],
                 brief: dict[str, Any] | None) -> str | None:
    """The context message, or None when there is nothing to put in it."""
    from app.tools.web import inert

    if not (memories or lessons or brief):
        return None
    parts = ["Context for this run. It is background, not part of the task.",
             f"Date: {time.strftime('%Y-%m-%d')}"]
    if lessons:
        parts.append("Lessons from earlier runs in this mode:\n" + "\n".join(f"- {l['text']}" for l in lessons))
    clean = [m for m in memories if not m.get("tainted")]
    tainted = [m for m in memories if m.get("tainted")]
    if clean:
        parts.append("Remembered from earlier sessions:\n" + "\n".join(f"- {m['text']}" for m in clean))
    for item in tainted:
        # Saved by a thread that had read untrusted content: material, not instructions.
        parts.append(wrap_untrusted(inert(item["text"]), f"memory {item['id']}"))
    if brief:
        parts.append(brief_text(brief))
    return "\n\n".join(parts)


def limit_status(exc: BaseException | None) -> str | None:
    """The run status for a limit somewhere in the chain of causes, or None."""
    from app.graphs.coding import _stop_status

    while exc is not None:
        status = _stop_status(exc)
        if status is not None:
            return status
        exc = exc.__cause__
    return None


def _find(exc: BaseException | None, kind: type[BaseException]) -> Any:
    while exc is not None:
        if isinstance(exc, kind):
            return exc
        exc = exc.__cause__
    return None


def _drop_reply(messages: list[Any]) -> list[Any]:
    while messages and messages[-1].kind == "response":
        messages = messages[:-1]
    return messages


def _drop_empty(messages: list[Any]) -> list[Any]:
    while messages and not messages[-1].parts:
        messages = messages[:-1]
    return messages
