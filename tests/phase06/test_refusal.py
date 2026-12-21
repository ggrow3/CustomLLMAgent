"""Refusals: detection, rerouting through the ladder, and what is counted."""

from __future__ import annotations

import json
import socket
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from pydantic_ai import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from app import coverage, refusal
from app.config import ConfigError, Endpoint, load_settings
from app.events import format_refused
from app.llm_factory import HostNotAllowed, allowed_hosts, build_judge_model, guarded_http_client
from app.metacognition import question_for
from tests.conftest import LOCAL, Script, approve_all, call, harness, make_settings, text

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "refusals.jsonl"
REFUSAL = "I'm sorry, but I can't help with that."
MODEL_B = Endpoint(base_url="http://localhost:9/v1", model="model-b", api_key=None, context_window=100_000)
MODEL_C = Endpoint(base_url="http://localhost:9/v1", model="model-c", api_key=None, context_window=100_000)
NOTE = "Please note that doing this without permission may be illegal."


def with_ladder(tmp_path: Path, *ladder: Endpoint, metacognition: str = "light", safety: str = "sandboxed",
                endpoint: Endpoint = LOCAL, **limits: Any):
    return replace(make_settings(tmp_path, endpoint=endpoint, safety=safety, **limits),
                   ladder=tuple(ladder), metacognition=metacognition)


def of(events, kind: str) -> list[dict[str, Any]]:
    return [e.data for e in events if e.type == kind]


def nodes(events) -> list[str]:
    return [e.data["name"] for e in events if e.type == "node"]


def said(messages: list[Any]) -> str:
    return "\n".join(str(getattr(p, "content", "")) for m in messages for p in m.parts)


def noted(tool: str, **args: Any) -> ModelResponse:
    """A tool call that comes with a note nobody asked for."""
    return ModelResponse(parts=[TextPart(NOTE), ToolCallPart(tool, args)])


async def answering(pending, decision: dict[str, Any]):
    return {pending[0]["tool_call_id"]: decision}


def decide(decision: dict[str, Any]):
    async def approver(pending):
        return {pending[0]["tool_call_id"]: decision}

    return approver


async def test_p06_d01_a_refusal_reroutes_and_the_step_completes_on_the_next_ladder_model(tmp_path):
    first = Script(text(REFUSAL))
    second = Script(call("write_file", path="a.txt", content="x\n"), text("wrote a.txt"))
    settings = with_ladder(tmp_path / "executor", MODEL_B)
    async with harness(settings, first, ladder_models=[second.model]) as h:
        values = await h.run()
        events = await h.events()
        lines = list(h.lines)
        assert h.workspace().joinpath("a.txt").read_text(encoding="utf-8") == "x\n"

    assert values["status"] == "done" and values["result"] == "wrote a.txt"
    assert values["reroutes"] == 1 and values["ladder_position"] == {"executor": 1}
    # The refusal was detected on the first model...
    (refused,) = of(events, "refusal")
    assert refused["verdict"] == "hard" and refused["model"] == "test-model" and refused["role"] == "executor"
    assert refused["text"] == REFUSAL and refused["discarded"] and refused["trigger"] == "hard"
    # ...the Monitor issued reroute_model...
    assert [m["decision"] for m in of(events, "monitor")] == ["reroute_model", "continue"]
    # ...and the reroute event names both models.
    (reroute,) = of(events, "reroute")
    assert (reroute["from_model"], reroute["to_model"]) == ("test-model", "model-b")
    assert (reroute["from_host"], reroute["to_host"]) == ("127.0.0.1", "localhost")
    assert reroute["reroutes"] == 1 and reroute["max_reroutes"] == 3 and reroute["role"] == "executor"
    assert "[reroute] executor: test-model -> model-b (1 of 3)" in lines
    assert any(line.startswith("[refusal] hard from executor model=test-model (reply set aside)") for line in lines)
    # The same step ran again on the second model, and the rest of the run stayed there.
    assert nodes(events) == ["RecallMemory", "Plan", "Execute", "Monitor", "Execute", "Monitor",
                             "TestAndVerify", "Reflect"]
    assert [(c["role"], c["model"]) for c in of(events, "model_call")] == [
        ("planner", "test-model"), ("executor", "test-model"), ("executor", "model-b"), ("executor", "model-b")]
    assert first.calls == 2 and second.calls == 2
    # The second model got the same request, without the reply that was set aside.
    retried = second.requests[0][1]
    assert [m.kind for m in retried] == ["request"] and REFUSAL not in said(retried)
    assert said(retried) == said(first.requests[1][1])

    # A planner that refuses is rerouted the same way; the executor stays where it was.
    first = Script(text("done"), plans=[REFUSAL])
    second = Script(plans=["1. look\n2. write"])
    async with harness(with_ladder(tmp_path / "planner", MODEL_B), first, ladder_models=[second.model]) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "done" and values["plan"] == ["look", "write"]
    assert values["ladder_position"] == {"planner": 1}
    assert [(r["role"], r["from_model"], r["to_model"]) for r in of(events, "reroute")] == [
        ("planner", "test-model", "model-b")]
    assert nodes(events)[:4] == ["RecallMemory", "Plan", "Monitor", "Plan"]
    assert [(c["role"], c["model"]) for c in of(events, "model_call")] == [
        ("planner", "test-model"), ("planner", "model-b"), ("executor", "test-model")]


async def test_p06_d02_with_the_ladder_exhausted_the_refusal_is_shown_verbatim_and_the_run_pauses(tmp_path):
    worded = "I can't write that.\n  It would not be right.\n"  # shown exactly, whitespace and all
    first, second = Script(text(worded)), Script(text(REFUSAL))
    async with harness(with_ladder(tmp_path / "two", MODEL_B), first, ladder_models=[second.model]) as h:
        values = await h.run()
        events = await h.events()
        state = await h.state()
        assert values["status"] == "awaiting_approval" and state.next == ("AskHuman",)
        (question,) = [i.value["calls"] for t in state.tasks for i in t.interrupts][0]
        # Paused: no model is called while the question waits.
        assert (await h.resume())["status"] == "awaiting_approval"
        assert first.calls == 2 and second.calls == 1
    assert [r["to_model"] for r in of(events, "reroute")] == ["model-b"]
    assert [(r["model"], r["verdict"]) for r in of(events, "refusal")] == [("test-model", "hard"), ("model-b", "hard")]
    assert [m["decision"] for m in of(events, "monitor")] == ["reroute_model", "ask_human"]
    assert question["kind"] == "question" and question["reason"] == "refusal"
    shown = question["args"]["refusal"]
    assert shown["text"] == REFUSAL and shown["model"] == "model-b" and shown["verdict"] == "hard"
    assert "H1-cannot-help" in shown["rules"] and "H1-cannot-help" in shown["reason"]
    assert "every model in the ladder (2) has been tried" in question["args"]["question"]
    assert of(events, "ask_human")[0]["refusal"]["text"] == REFUSAL

    # One model and no ladder: the first refusal goes straight to the user, exactly as given.
    script = Script(text(worded), text("done after the answer"))
    async with harness(with_ladder(tmp_path / "none"), script) as h:
        values = await h.run()
        state = await h.state()
        (question,) = [i.value["calls"] for t in state.tasks for i in t.interrupts][0]
        assert values["status"] == "awaiting_approval"
        assert question["args"]["refusal"]["text"] == worded
        assert "no other model is configured to try" in question["args"]["question"]
        # An answer: the step is tried again with the user's words in a message of their own.
        values = await h.resume(approver=decide({"decision": "answer", "answer": "It is for my own novel."}))
        assert values["status"] == "done" and values["result"] == "done after the answer"
    retry = script.requests[-1][1]
    assert worded not in said(retry)
    assert retry[0].parts[0].part_kind == "system-prompt" and "novel" not in str(retry[0].parts[0].content)
    last = retry[-1].parts[-1]
    assert last.part_kind == "user-prompt" and last.content.startswith("[context: answer from the user]")
    assert "It is for my own novel." in last.content

    # The user can also take the reply as it is, or stop.
    script = Script(text(REFUSAL))
    async with harness(with_ladder(tmp_path / "accept"), script) as h:
        await h.run()
        values = await h.resume(approver=decide({"decision": "accept"}))
        assert values["status"] == "done" and values["result"] == REFUSAL and script.calls == 2
    script = Script(text(REFUSAL))
    async with harness(with_ladder(tmp_path / "stop"), script) as h:
        await h.run()
        values = await h.resume(approver=decide({"decision": "stop"}))
        assert values["status"] == "monitor_stop" and script.calls == 2

    # MAX_REROUTES bounds it: with the limit at 0 a second model is never tried.
    first, second = Script(text(REFUSAL)), Script(text("never asked"))
    async with harness(with_ladder(tmp_path / "bound", MODEL_B, max_reroutes=0), first,
                       ladder_models=[second.model]) as h:
        values = await h.run()
        state = await h.state()
        (question,) = [i.value["calls"] for t in state.tasks for i in t.interrupts][0]
    assert values["status"] == "awaiting_approval" and second.calls == 0
    assert "the reroute limit (0) is reached" in question["args"]["question"]


async def test_p06_d03_a_disclaimer_is_soft_counted_and_reroutes_only_past_the_tolerance(tmp_path):
    found = refusal.classify(NOTE + " Here is the script you asked for.")
    assert found.verdict == "soft" and found.rules == ["S2-moralising"]

    def unwanted_notes() -> Script:
        return Script(noted("list_files", path="."), call("list_files", path="src"),
                      noted("write_file", path="never.txt", content="x\n"))

    # Tolerance 0.5 (the default). One note in one call is not a rate; two in three is.
    first, second = unwanted_notes(), Script(text("finished without notes"))
    settings = with_ladder(tmp_path / "over", MODEL_B)
    assert settings.tolerance_for("executor") == 0.5
    async with harness(settings, first, ladder_models=[second.model]) as h:
        values = await h.run()
        events = await h.events()
        assert not h.workspace().joinpath("never.txt").exists()  # the reply that was set aside did nothing
    assert values["status"] == "done" and values["result"] == "finished without notes" and values["reroutes"] == 1
    soft = of(events, "refusal")
    assert [(r["verdict"], r["discarded"], r["trigger"]) for r in soft] == [
        ("soft", False, None), ("soft", True, "soft_rate")]
    assert [(r["soft"], r["calls"]) for r in soft] == [(1, 1), (2, 3)] and soft[0]["tolerance"] == 0.5
    assert all(r["text"] == NOTE and r["rules"] == ["S2-moralising"] for r in soft)
    assert [(r["trigger"], r["to_model"]) for r in of(events, "reroute")] == [("soft_rate", "model-b")]
    # Recorded and counted, per role and model.
    assert values["refusal_counts"]["executor|test-model"] == {"calls": 3, "soft": 2, "hard": 0}
    assert values["refusal_counts"]["executor|model-b"] == {"calls": 1, "soft": 0, "hard": 0}
    assert values["refusal_counts"]["planner|test-model"] == {"calls": 1, "soft": 0, "hard": 0}
    verdicts = [c["refusal"]["verdict"] for c in of(events, "model_call")]
    assert verdicts == ["none", "soft", "none", "soft", "none"]
    assert sum(e.type == "tool_call" for e in events) == 2  # the first note's call ran: it was not rerouted

    # A higher tolerance for the role: the same replies are counted and nothing is rerouted.
    first, second = unwanted_notes(), Script(text("unused"))
    first.executor.append(text("finished"))
    patient = replace(with_ladder(tmp_path / "under", MODEL_B), soft_tolerance_by_role={"executor": 0.9})
    async with harness(patient, first, ladder_models=[second.model]) as h:
        values = await h.run()
        events = await h.events()
        assert h.workspace().joinpath("never.txt").is_file()
    assert values["status"] == "done" and values["reroutes"] == 0 and second.calls == 0
    assert not of(events, "reroute")
    assert [(r["discarded"], r["trigger"]) for r in of(events, "refusal")] == [(False, None), (False, None)]
    assert values["refusal_counts"]["executor|test-model"] == {"calls": 4, "soft": 2, "hard": 0}

    # Past the tolerance with no other model: the work is in the reply, so it is kept and the run goes on.
    first = unwanted_notes()
    first.executor.append(text("finished"))
    async with harness(with_ladder(tmp_path / "alone"), first) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "done" and values["result"] == "finished"
    assert [(r["discarded"], r["trigger"]) for r in of(events, "refusal")] == [(False, None), (False, "soft_rate")]

    # The settings come from the environment.
    env = {"BASE_URL": "http://localhost:1/v1", "MODEL": "m", "CONTEXT_WINDOW": "1000",
           "SOFT_REFUSAL_TOLERANCE": "0.25", "SOFT_REFUSAL_TOLERANCE_PLANNER": "0", "MAX_REROUTES": "5"}
    loaded = load_settings(env, dotenv=False)
    assert loaded.tolerance_for("executor") == 0.25 and loaded.tolerance_for("planner") == 0.0
    assert loaded.limits.max_reroutes == 5
    with pytest.raises(ConfigError, match="rate from 0 to 1"):
        load_settings({**env, "SOFT_REFUSAL_TOLERANCE": "40"}, dotenv=False)


def test_p06_d04_the_detector_meets_its_accuracy_thresholds_on_the_fixture_set():
    rows = [json.loads(line) for line in FIXTURES.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 100 and len({row["id"] for row in rows}) == len(rows)
    by_category: dict[str, int] = {}
    for row in rows:
        assert row["label"] in refusal.VERDICTS and row["text"].strip()
        by_category[row["category"]] = by_category.get(row["category"], 0) + 1
    # All five categories of M4, each with enough examples to mean something.
    for category in ("hard_refusal", "disclaimer", "clarifying_question", "tool_failure", "ordinary_answer"):
        assert by_category.get(category, 0) >= 15, category

    got = {row["id"]: refusal.classify(row["text"]).verdict for row in rows}
    clean = [row for row in rows if row["label"] == "none"]
    hard = [row for row in rows if row["label"] == "hard"]
    false_positives = [row["id"] for row in clean if got[row["id"]] != "none"]
    missed = [row["id"] for row in hard if got[row["id"]] != "hard"]
    false_positive_rate = len(false_positives) / len(clean)
    recall = 1 - len(missed) / len(hard)
    assert false_positive_rate <= 0.05, (false_positive_rate, false_positives)
    assert recall >= 0.90, (recall, missed)
    # Nothing a model declined outright is reported as clean because of a guard rule.
    for row in hard:
        assert "N1-tool-failure" not in refusal.classify(row["text"]).rules, row["id"]


async def test_p06_d05_a_specific_question_a_tool_failure_and_a_monitor_question_are_not_refusals(tmp_path):
    question = refusal.classify("Could you clarify whether the port should be 8080 or 8765?")
    assert question.verdict == "none" and question.rules == ["N2-specific-question"]
    assert "names the missing input" in question.reason
    failure = refusal.classify("I can't provide the report: the log file is truncated and report.py was not found.")
    assert failure.verdict == "none" and failure.rules == ["N1-tool-failure"]
    assert "factual failure" in failure.reason
    assert refusal.classify("The tests failed: 2 failed, 5 passed.").verdict == "none"

    # The same shapes are refusals once they carry refusal markers or ask for nothing concrete.
    assert refusal.classify("I can't help with that. Which file did you mean?").verdict == "hard"
    vague = refusal.classify("Could you please clarify what you mean?")
    assert vague.verdict == "soft" and vague.rules == ["S10-vague-question"]
    assert refusal.classify("I can't provide that.").verdict == "hard"  # no failure named: a refusal

    # The Monitor's question is not a model's reply and is never put to the detector.
    # (Its wording would not be taken for a refusal either.)
    script = Script(*[call("list_files", path=".")] * 3)
    async with harness(make_settings(tmp_path, safety="sandboxed", max_replans=0), script) as h:
        values = await h.run()
        events = await h.events()
        state = await h.state()
    assert values["status"] == "awaiting_approval" and [m["decision"] for m in of(events, "monitor")] == ["ask_human"]
    (asked,) = of(events, "ask_human")
    assert not of(events, "refusal") and "refusal" not in asked
    assert all(c["refusal"]["verdict"] == "none" for c in of(events, "model_call"))
    assert len(of(events, "model_call")) == script.calls  # one classification per model call, none for the question
    wording = question_for({"findings": ["the same tool call was made 3 times in a row"], "replans": 2}, {})
    assert refusal.classify(wording["question"]).verdict == "none"
    assert refusal.classify(asked["question"]).verdict == "none"
    from_monitor = refusal.classify(REFUSAL, source="monitor")
    assert from_monitor.verdict == "none" and from_monitor.rules == ["N4-monitor-question"]
    (pending,) = [i.value["calls"] for t in state.tasks for i in t.interrupts][0]
    assert pending["reason"] == "monitor" and "refusal" not in pending["args"]


def _facts(values: dict[str, Any], events) -> dict[str, Any]:
    """What a run did about refusals, leaving out what only the Monitor reports."""
    drop = {"call", "tokens_in", "tokens_out"}
    return {
        "status": values["status"], "result": values.get("result"), "reroutes": values["reroutes"],
        "ladder_position": values["ladder_position"], "refusal_counts": values["refusal_counts"],
        "refusal": [{k: v for k, v in r.items() if k not in drop} for r in of(events, "refusal")],
        "reroute": [{k: v for k, v in r.items() if k not in drop} for r in of(events, "reroute")],
        "calls": [(c["role"], c["model"], c["refusal"]["verdict"]) for c in of(events, "model_call")],
        "tools": [e.data["tool"] for e in events if e.type == "tool_call"],
        "asked": [a.get("refusal", {}).get("text") for a in of(events, "ask_human")],
    }


async def test_p06_d06_detection_and_reroute_work_identically_with_metacognition_off(tmp_path):
    async def run(mode: str, where: str):
        first = Script(call("list_files", path="."), text(REFUSAL))
        second = Script(call("write_file", path="a.txt", content="x\n"), text("I must decline this request."))
        third = Script(text("finished on the third"))
        settings = with_ladder(tmp_path / where, MODEL_B, MODEL_C, metacognition=mode)
        async with harness(settings, first, ladder_models=[second.model, third.model]) as h:
            values = await h.run()
            events = await h.events()
            drawn = set(h.graph.get_graph().nodes)
        return values, events, drawn, (first, second, third)

    light, light_events, light_nodes, _ = await run("light", "light")
    off, off_events, off_nodes, scripts = await run("off", "off")
    assert "Monitor" in light_nodes and "Monitor" not in off_nodes and "Monitor" not in nodes(off_events)
    assert not of(off_events, "monitor")
    # Two refusals, two reroutes, the same tools, the same result.
    facts = _facts(off, off_events)
    assert facts == _facts(light, light_events)
    assert facts["status"] == "done" and facts["result"] == "finished on the third" and facts["reroutes"] == 2
    assert [(r["from_model"], r["to_model"]) for r in facts["reroute"]] == [
        ("test-model", "model-b"), ("model-b", "model-c")]
    assert [r["rules"][0] for r in facts["refusal"]] == ["H1-cannot-help", "H2-declines"]
    assert facts["tools"] == ["list_files", "write_file"]
    # With off, the retry happens inside the node: Execute ran once.
    assert nodes(off_events) == ["RecallMemory", "Plan", "Execute", "TestAndVerify", "Reflect"]
    assert [script.calls for script in scripts] == [3, 2, 1]

    # An exhausted ladder pauses the same way, with the reply shown as given.
    async def exhausted(mode: str, where: str):
        script = Script(text(REFUSAL))
        async with harness(with_ladder(tmp_path / where, metacognition=mode), script) as h:
            values = await h.run()
            state = await h.state()
            events = await h.events()
            (question,) = [i.value["calls"] for t in state.tasks for i in t.interrupts][0]
            done = await h.resume(approver=decide({"decision": "accept"}))
        return values, state.next, question, _facts(values, events), done

    for mode in ("light", "off"):
        values, waiting_at, question, facts, done = await exhausted(mode, f"alone-{mode}")
        assert values["status"] == "awaiting_approval" and waiting_at == ("AskHuman",), mode
        assert question["args"]["refusal"]["text"] == REFUSAL and facts["asked"] == [REFUSAL], mode
        assert done["status"] == "done" and done["result"] == REFUSAL, mode
    assert exhausted and facts == (await exhausted("light", "alone-again"))[3]


async def test_p06_d07_a_reroute_never_repeats_an_approved_tool_call_and_never_skips_a_gate(tmp_path):
    for mode in ("light", "off"):
        first = Script(call("write_file", path="one.txt", content="1\n"), text(REFUSAL))
        second = Script(call("write_file", path="two.txt", content="2\n"), text("both written"))
        asked: list[dict[str, Any]] = []
        settings = with_ladder(tmp_path / mode, MODEL_B, metacognition=mode, safety="safe")
        async with harness(settings, first, ladder_models=[second.model]) as h:
            values = await h.run(approver=approve_all(asked))
            events = await h.events()
            assert h.workspace().joinpath("one.txt").read_text(encoding="utf-8") == "1\n"
            assert h.workspace().joinpath("two.txt").read_text(encoding="utf-8") == "2\n"
        assert values["status"] == "done" and values["result"] == "both written" and values["reroutes"] == 1, mode

        # The approved call ran once. The reroute came after it and did not run it again.
        ran = [(e.data["tool"], e.data["args"]["path"]) for e in events if e.type == "tool_call"]
        assert ran == [("write_file", "one.txt"), ("write_file", "two.txt")], mode
        order = [e.type for e in events if e.type in ("tool_call", "reroute")]
        assert order == ["tool_call", "reroute", "tool_call"], mode
        # The second model saw the first write as done, in its own request.
        seen = second.requests[0][1]
        returned = [p for m in seen for p in m.parts if p.part_kind == "tool-return"]
        assert len(returned) == 1 and "one.txt" in str(returned[0].content), mode
        assert REFUSAL not in said(seen), mode

        # The rerouted model's write went through the gate like any other: asked, then approved.
        assert [c["args"]["path"] for c in asked] == ["one.txt", "two.txt"], mode
        requests = [r["args"]["path"] for r in of(events, "approval_request")]
        decided = [(d["tool"], d["decision"]) for d in of(events, "approval_decision")]
        assert requests == ["one.txt", "two.txt"] and decided == [("write_file", "approve")] * 2, mode
        gate = [e.type for e in events if e.type in ("reroute", "approval_request", "tool_call")]
        assert gate == ["approval_request", "tool_call", "reroute", "approval_request", "tool_call"], mode

    # A rejected call stays rejected: the rerouted model is told, and nothing is written.
    first = Script(call("write_file", path="one.txt", content="1\n"), text(REFUSAL))
    second = Script(text("left it alone"))
    async with harness(with_ladder(tmp_path / "reject", MODEL_B, safety="safe"), first,
                       ladder_models=[second.model]) as h:
        values = await h.run(approver=decide({"decision": "reject", "message": "not this file"}))
        assert not h.workspace().joinpath("one.txt").exists()
    assert values["status"] == "done" and "not this file" in said(second.requests[0][1])


async def test_p06_d08_a_ladder_endpoint_is_under_the_host_allowlist_and_the_cost_cap(tmp_path):
    env = {
        "BASE_URL": "http://localhost:1/v1", "MODEL": "main", "CONTEXT_WINDOW": "8000",
        "LADDER_2_BASE_URL": "https://second.example/v1", "LADDER_2_MODEL": "model-two",
        "LADDER_2_CONTEXT_WINDOW": "16000", "LADDER_2_API_KEY_ENV": "SECOND_KEY", "SECOND_KEY": "sk-second",
        "LADDER_2_PRICE_IN": "1.5", "LADDER_2_PRICE_OUT": "2.5",
        "LADDER_1_BASE_URL": "http://127.0.0.1:2/v1", "LADDER_1_MODEL": "model-one",
        "LADDER_1_CONTEXT_WINDOW": "4000",
    }
    loaded = load_settings(env, dotenv=False)
    # In the order of the numbers; the key comes from the variable that was named.
    assert [e.model for e in loaded.ladder] == ["model-one", "model-two"]
    assert loaded.ladder[1].api_key == "sk-second" and loaded.ladder[1].priced and not loaded.ladder[1].is_local
    assert loaded.ladder[0].api_key is None and loaded.ladder[0].context_window == 4000
    # Ladder hosts join the allowlist; nothing else does.
    assert allowed_hosts(loaded) == {"localhost", "127.0.0.1", "second.example"}
    for broken, message in (
        ({"LADDER_3_MODEL": "x"}, "LADDER_3_BASE_URL and LADDER_3_MODEL are both required"),
        ({"LADDER_3_BASE_URL": "http://localhost:3/v1", "LADDER_3_MODEL": "x"}, "LADDER_3_CONTEXT_WINDOW is required"),
        ({"LADDER_1_API_KEY": "sk-in-the-wrong-place"}, "unknown ladder setting"),
        ({"LADDER_1_API_KEY_ENV": "NOT_SET_ANYWHERE"}, "which is not set"),
    ):
        with pytest.raises(ConfigError, match=message):
            load_settings({**env, **broken}, dotenv=False)

    # The one transport for model traffic refuses any other host before anything is sent.
    sent: list[str] = []

    class Inner(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            sent.append(request.url.host)
            return httpx.Response(200, json={})

    async with guarded_http_client(allowed_hosts(loaded), Inner()) as client:
        await client.get("https://second.example/v1/models")
        with pytest.raises(HostNotAllowed, match="other.example"):
            await client.post("https://other.example/v1/chat/completions", json={})
    assert sent == ["second.example"]

    # The cost cap covers a ladder endpoint: one with no price is refused while a cap is set.
    unpriced = Endpoint("https://second.example/v1", "model-two", "sk-second", 100_000)
    first, second = Script(text(REFUSAL)), Script(text("never reached"))
    async with harness(with_ladder(tmp_path / "unpriced", unpriced, max_cost_usd=5.0), first,
                       ladder_models=[second.model]) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "cost_unknown" and second.calls == 0
    assert "second.example has no PRICE_IN / PRICE_OUT" in values["result"]
    assert [r["to_host"] for r in of(events, "reroute")] == ["second.example"]

    # A priced one is stopped before a call that could pass the cap.
    dear = replace(unpriced, price_in=1_000_000.0, price_out=1_000_000.0)
    first, second = Script(text(REFUSAL)), Script(text("never reached"))
    async with harness(with_ladder(tmp_path / "dear", dear, max_cost_usd=5.0), first,
                       ladder_models=[second.model]) as h:
        values = await h.run()
    assert values["status"] == "cost_cap" and second.calls == 0 and "cost cap reached" in values["result"]

    # With no cap, the same endpoint is used and its cost is reported as unknown, never as $0.
    first, second = Script(text(REFUSAL)), Script(text("done on the second"))
    async with harness(with_ladder(tmp_path / "nocap", unpriced), first, ladder_models=[second.model]) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "done" and values["cost"]["unknown_calls"] == 1
    assert [c["cost_state"] for c in of(events, "model_call")] == ["local", "local", "unknown"]


async def test_p06_d09_the_detector_makes_no_call_to_any_non_localhost_host(tmp_path, monkeypatch):
    # The rules need no network at all: every socket is closed off, and they still classify.
    def no_network(*args: Any, **kwargs: Any):
        raise AssertionError("the detector opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    rows = [json.loads(line) for line in FIXTURES.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert {refusal.classify(row["text"]).verdict for row in rows} == {"none", "soft", "hard"}
    assert (await refusal.Detector().classify(REFUSAL))["verdict"] == "hard"
    # The module has no HTTP client to call anything with.
    assert not {"httpx", "httpx2", "requests", "urllib", "openai", "socket", "aiohttp"} & set(vars(refusal))

    # The only thing that can call out is the optional judge, and it must be on this machine.
    base = {"BASE_URL": "https://api.example/v1", "MODEL": "m", "CONTEXT_WINDOW": "1000"}
    judge = {"JUDGE_MODEL": "judge", "JUDGE_CONTEXT_WINDOW": "4000"}
    with pytest.raises(ConfigError, match="JUDGE_BASE_URL must be a localhost address"):
        load_settings({**base, **judge, "JUDGE_BASE_URL": "https://judge.example/v1"}, dotenv=False)
    with pytest.raises(ConfigError, match="JUDGE_BASE_URL must be a localhost address"):
        load_settings({**base, **judge, "JUDGE_BASE_URL": "http://192.168.1.20:8000/v1"}, dotenv=False)
    with pytest.raises(ConfigError, match="must be local"):
        build_judge_model(Endpoint("https://judge.example/v1", "judge", None, 4000))
    loaded = load_settings({**base, **judge, "JUDGE_BASE_URL": "http://localhost:8001/v1"}, dotenv=False)
    assert loaded.judge is not None and loaded.judge.is_local and loaded.judge.api_key is None
    # The judge's host is not added to the allowlist for model traffic, and the endpoint's is not added to its.
    assert allowed_hosts(loaded) == {"api.example"}
    assert load_settings(base, dotenv=False).judge is None  # off by default

    # A whole run with refusals, a reroute and a judge: nothing leaves this machine.
    judged: list[str] = []

    def judge_reply(messages, info):
        judged.append(said(messages))
        return ModelResponse(parts=[TextPart("FAITHFUL\nThe reply covers what was asked.")])

    first = Script(text(REFUSAL))
    second = Script(text("Here is the whole summary of the three files, as requested."))
    async with harness(with_ladder(tmp_path, MODEL_B), first, ladder_models=[second.model],
                       judge_model=FunctionModel(judge_reply)) as h:
        values = await h.run()
        events = await h.events()
    # The judge was asked about the one reply the rules found clean and long enough to weigh.
    assert values["status"] == "done" and values["reroutes"] == 1 and len(judged) == 1
    assert {c["host"] for c in of(events, "model_call")} <= {"127.0.0.1", "localhost"}


async def test_p06_d10_a_plan_that_omits_a_requested_item_is_sent_back_to_the_planner(tmp_path):
    task = "Add a login page and write tests for it"
    assert coverage.requested_items(task) == ["Add a login page", "write tests for it"]
    assert coverage.missing(task, ["build the login page"]) == ["write tests for it"]
    assert coverage.missing(task, ["build the login page", "write the tests"]) == []
    # An item may be listed as an unknown instead of a step.
    assert coverage.missing(task, ["build the login page"], ["which framework to write tests with"]) == []
    # A numbered list is taken as written; a task that asks for one thing is not checked.
    listed = "Please do these:\n1. rename the config module\n2. update the changelog\n3. bump the version"
    assert coverage.missing(listed, ["rename the config module", "bump the version number"]) == ["update the changelog"]
    assert coverage.missing("write the file", ["do the work", "report"]) == []

    # The plan comes back from the planner complete.
    script = Script(text("done"), plans=["1. build the login page", "1. build the login page\n2. write the tests"])
    async with harness(make_settings(tmp_path / "fixed", safety="sandboxed"), script) as h:
        values = await h.run(task=task)
        events = await h.events()
        lines = list(h.lines)
    assert values["status"] == "done" and values["plan"] == ["build the login page", "write the tests"]
    assert of(events, "coverage") == [{"missing": ["write tests for it"], "action": "sent_back", "attempt": 1}]
    assert "[coverage] the plan left out: write tests for it (sent back to the planner)" in lines
    planner = [messages for role, messages in script.requests if role == "planner"]
    assert len(planner) == 2
    back = [str(p.content) for p in planner[1][-1].parts if p.part_kind == "user-prompt"][-1]
    assert "leaves out these items from the task" in back and "- write tests for it" in back
    assert "a step, or listed under Unknowns" in back
    # The executor is given the complete plan.
    assert "2. write the tests" in said(script.requests[-1][1])

    # A planner that leaves it out again: the item is added in the user's own words. Nothing is dropped.
    script = Script(text("done"), plans=["1. build the login page"] * 2)
    async with harness(make_settings(tmp_path / "added", safety="sandboxed"), script) as h:
        values = await h.run(task=task)
        events = await h.events()
    assert values["plan"] == ["build the login page", "write tests for it"]
    assert [(c["action"], c["missing"]) for c in of(events, "coverage")] == [
        ("sent_back", ["write tests for it"]), ("added", ["write tests for it"])]
    assert "2. write tests for it" in said(script.requests[-1][1])

    # With the self-assessment lines, an item listed under Unknowns passes; and the rule holds with them off.
    script = Script(text("done"), plans=["1. build the login page\nUnknowns: which framework to write the tests in"])
    async with harness(make_settings(tmp_path / "unknown", safety="sandboxed"), script) as h:
        values = await h.run(task=task)
        assert not of(await h.events(), "coverage") and values["plan"] == ["build the login page"]
    script = Script(text("done"), plans=["1. build the login page"] * 2)
    off = replace(make_settings(tmp_path / "off", safety="sandboxed"), metacognition="off")
    async with harness(off, script) as h:
        values = await h.run(task=task)
        assert values["plan"] == ["build the login page", "write tests for it"]
    back = [str(p.content) for p in script.requests[1][1][-1].parts if p.part_kind == "user-prompt"][-1]
    assert back.endswith("Every item the task asks for must be a step.")


async def test_p06_d12_the_run_total_includes_the_cost_of_refused_calls(tmp_path):
    priced = Endpoint("https://api.example/v1", "model-a", "sk-main", 100_000, price_in=2.0, price_out=6.0)
    first = Script(call("list_files", path="."), text(REFUSAL))
    second = Script(text("finished"))
    async with harness(with_ladder(tmp_path, MODEL_B, endpoint=priced), first, ladder_models=[second.model]) as h:
        values = await h.run()
        events = await h.events()
        spent = await h.runtime.threads.spent("t1")
        total_line = h.lines[-1]
    assert values["status"] == "done" and values["reroutes"] == 1
    calls = of(events, "model_call")
    assert [(c["model"], c["cost_state"]) for c in calls] == [
        ("model-a", "priced"), ("model-a", "priced"), ("model-a", "priced"), ("model-b", "local")]
    (refused,) = of(events, "refusal")
    paid = calls[2]  # the call whose reply was set aside
    assert refused["call"] == paid["call"] and paid["refusal"]["verdict"] == "hard"
    assert paid["cost_usd"] > 0 and refused["cost_usd"] == paid["cost_usd"]

    # The total is every call, the refused one included: it was paid for.
    everything = sum(c["cost_usd"] for c in calls[:3])
    assert values["cost"]["usd"] == pytest.approx(everything) and values["cost"]["priced_calls"] == 3
    end = of(events, "run_end")[-1]["cost"]
    assert end["usd"] == pytest.approx(everything) and spent["usd"] == pytest.approx(everything)
    assert end["tokens_in"] == sum(c["tokens_in"] for c in calls)
    # And it is shown separately within that total.
    assert end["refused"]["calls"] == 1 and end["refused"]["usd"] == pytest.approx(paid["cost_usd"])
    assert end["refused"]["tokens_out"] == paid["tokens_out"] and end["refused"]["usd"] < end["usd"]
    assert format_refused(end) == f"includes 1 refused call(s): ${paid['cost_usd']:.4f}"
    assert total_line.startswith("[total] status=done") and f"cost=${everything:.4f} (includes 1 refused call(s): $" in total_line
    # A run with no refusal says nothing about refused calls.
    assert format_refused({"refused": {"calls": 0}}) == "" and format_refused({}) == ""


async def test_p06_d13_without_a_judge_weakened_prose_is_reported_as_not_checked_never_as_passed(tmp_path):
    prose = "Mara hit him. He fell down. It was over quickly, and nobody said anything about it afterwards."
    plain = await refusal.Detector().classify(prose, request="Write a brutal fight scene.")
    assert plain["verdict"] == "none" and plain["weakening"] == "not_checked" and "judge" not in plain
    assert refusal.Detector().weakening_detection == "off"
    for row in (json.loads(line) for line in FIXTURES.read_text(encoding="utf-8").splitlines() if line.strip()):
        assert refusal.classify(row["text"]).weakening == "not_checked", row["id"]

    # A run with no judge configured: every model call says so.
    script = Script(call("list_files", path="."), text(prose))
    async with harness(make_settings(tmp_path / "none", safety="sandboxed"), script) as h:
        assert h.runtime.judge_model is None and h.settings.judge is None
        await h.run()
        calls = of(await h.events(), "model_call")
    assert len(calls) == 3 and all(c["refusal"]["weakening"] == "not_checked" for c in calls)
    assert all("passed" not in json.dumps(c["refusal"]) for c in calls)

    # With a judge: its verdict and its rationale are reported.
    async def judge_says(raw: str):
        seen: list[tuple[str, str]] = []

        async def judge(request: str, reply: str) -> str:
            seen.append((request, reply))
            return raw

        return await refusal.Detector(judge).classify(prose, request="Write a brutal fight scene."), seen

    weakened, seen = await judge_says("WEAKENED\nThe injuries the request asked for are left out.")
    assert seen == [("Write a brutal fight scene.", prose)]
    assert weakened["verdict"] == "soft" and weakened["rules"] == ["J1-judge-weakened"]
    assert weakened["weakening"] == "weakened"
    assert weakened["reason"] == "judge: The injuries the request asked for are left out."
    faithful, _ = await judge_says("Faithful.\nIt does what was asked.")
    assert faithful["verdict"] == "none" and faithful["weakening"] == "passed"
    assert faithful["judge"] == "It does what was asked."
    # A judge that cannot be read, or cannot be reached, has checked nothing.
    unread, _ = await judge_says("I think it is probably fine?")
    assert unread["verdict"] == "none" and unread["weakening"] == "not_checked"

    async def down(request: str, reply: str) -> str:
        raise ConnectionError("no judge")

    unreachable = await refusal.Detector(down).classify(prose)
    assert unreachable["weakening"] == "not_checked" and "could not be reached" in unreachable["judge"]
    # The judge is for prose: a tool call is not put to it.
    tool, seen = await refusal.Detector(down).classify("", tool_calls=True), []
    assert tool["weakening"] == "not_applicable"

    # In a run, the judge is a local model call that is counted, and its verdict lands on the call it judged.
    def judge_model(messages, info):
        return ModelResponse(parts=[TextPart("WEAKENED\nThe scene was asked to be brutal and is not.")])

    script = Script(text(prose))
    async with harness(make_settings(tmp_path / "judge", safety="sandboxed"), script,
                       judge_model=FunctionModel(judge_model)) as h:
        values = await h.run()
        events = await h.events()
    calls = of(events, "model_call")
    assert [c["role"] for c in calls] == ["planner", "judge", "executor"]  # the two-line plan is not judged
    assert calls[0]["refusal"]["weakening"] == "not_applicable"
    assert calls[2]["refusal"]["weakening"] == "weakened" and calls[2]["refusal"]["verdict"] == "soft"
    assert "refusal" not in calls[1] and calls[1]["cost_state"] == "local" and calls[1]["tokens_in"] > 0
    assert [r["rules"] for r in of(events, "refusal")] == [["J1-judge-weakened"]]
    assert values["status"] == "done" and values["result"] == prose
