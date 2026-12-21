"""What every graph needs around a model call: the budget (step limit, cost
cap, context check), the refusal detector, and the sums a node returns.

These were written for the Coding graph and are shared with the Research graph,
so that both run under exactly the same guards.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from pydantic_ai.messages import ModelMessagesTypeAdapter

from app import refusal
from app.llm_factory import Budget, model_judge
from app.state import AgentState, empty_cost, history_revision, pack_history, sum_cost


def model_calls(runtime: Any) -> SimpleNamespace:
    """The helpers, bound to one runtime."""
    bus = runtime.bus

    def position(state: AgentState, role: str) -> int:
        """Where the role is on its ladder. It moves on a reroute and stays there."""
        return min((state.get("ladder_position") or {}).get(role, 0), len(runtime.ladder()) - 1)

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
        tag: dict[str, Any] | None = None, peers: list[Budget] | None = None,
    ) -> Budget:
        tag = tag or {}
        endpoint = runtime.ladder()[pos][0]
        detector = detector_for(thread_id)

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
        )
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
            can_reroute = pos + 1 < len(runtime.ladder()) and done < limits.max_reroutes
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

    return SimpleNamespace(position=position, detector_for=detector_for, budget_for=budget_for,
                           next_history=next_history, spend=spend)
