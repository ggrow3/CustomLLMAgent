"""Metacognition: self-assessment, the Monitor's signals and its decisions."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from app.agents.coding import AssessedPlan, Plan, Report, build_executor, build_planner
from app.main import run_cli
from app.metacognition import NO_PROGRESS_STEPS, REPEAT_LIMIT, failure_signature, split_assessment
from app.policy import ROLE_INSTRUCTIONS
from app.sandbox import SandboxResult
from tests.conftest import Script, approve_all, call, harness, make_settings, text, work_requests

LIST = dict(path=".")
PLAN_WITH_ASSESSMENT = (
    "1. look at the files\n2. write the fix\n"
    "Confidence: 0.6\nAssumptions: the project uses pytest; Python 3.12\nUnknowns: which module holds the parser"
)


def nodes(events) -> list[str]:
    return [e.data["name"] for e in events if e.type == "node"]


def decisions(events) -> list[str]:
    return [e.data["decision"] for e in events if e.type == "monitor"]


def fired(event) -> dict[str, Any]:
    return {s["name"]: s["value"] for s in event.data["signals"] if s["fired"]}


def user_prompts(messages: list[Any]) -> list[str]:
    return [str(p.content) for m in messages for p in m.parts if p.part_kind == "user-prompt"]


class FakeSandbox:
    """Stands in for the container: the test command fails until `passes` says otherwise."""

    def __init__(self, passes=lambda workspace: False) -> None:
        self.passes, self.commands = passes, []

    async def run(self, command, workspace, network=False, timeout=None, on_output=None):
        self.commands.append(command)
        if self.passes(Path(workspace)):
            return SandboxResult(0, "1 passed in 0.01s")
        # The timing differs on every run; the failure itself is the same.
        return SandboxResult(1, f"FAILED test_calc.py::test_add - assert -1 == 3\n1 failed in 0.{len(self.commands)}3s")


async def test_p05_d01_the_default_graph_has_the_monitor_and_a_normal_run_ends_as_before(settings):
    """Phases 1-4 run with this default: `scripts/check.ps1 -Phase 5` runs every one of their tests."""
    assert settings.metacognition == "light"  # what every earlier test's settings use
    script = Script(call("list_files", **LIST), call("write_file", path="a.txt", content="x\n"), text("done"))
    async with harness(settings, script) as h:
        compiled = set(h.graph.get_graph().nodes)
        assert {"Monitor", "AskHuman"} <= compiled
        assert {"RecallMemory", "Plan", "Execute", "ApprovalGate", "TestAndVerify", "Reflect"} <= compiled
        seen: list[dict[str, Any]] = []
        values = await h.run(approver=approve_all(seen))
        events = await h.events()

    # The run does what it did before the Monitor existed.
    assert values["status"] == "done" and values["result"] == "done" and values["replans"] == 0
    assert (settings.data_dir / "local" / "workspaces" / "t1" / "a.txt").read_text(encoding="utf-8") == "x\n"
    assert [c["tool"] for c in seen] == ["write_file"]
    assert script.calls == 4  # the planner and three executor calls, as before
    # The Monitor ran after each Execute step and let it go on.
    assert nodes(events) == ["RecallMemory", "Plan", "Execute", "Monitor", "ApprovalGate",
                             "Execute", "Monitor", "TestAndVerify", "Reflect"]
    assert decisions(events) == ["continue", "continue"]
    assert all(not fired(e) for e in events if e.type == "monitor")


async def test_p05_d02_the_same_tool_call_three_times_triggers_replan(tmp_path):
    assert REPEAT_LIMIT == 3
    script = Script(*[call("list_files", **LIST)] * 3, text("done"))
    async with harness(make_settings(tmp_path / "read", safety="sandboxed"), script) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "done" and values["replans"] == 1
    assert decisions(events) == ["replan", "continue"]
    replan = next(e for e in events if e.type == "monitor")
    assert fired(replan) == {"repeated_tool_call": 3}
    assert replan.data["replans"] == 1 and "list_files" in replan.data["findings"][0]
    assert nodes(events) == ["RecallMemory", "Plan", "Execute", "Monitor", "Plan", "Execute", "Monitor",
                             "TestAndVerify", "Reflect"]
    # The loop was cut after the third call: a fourth identical request was never sent.
    # (Since Phase 8, a run that needed a replan ends with one reflection call.)
    assert [role for role, _ in script.requests] == ["planner", "executor", "executor", "executor",
                                                     "planner", "executor", "reflector"]
    assert sum(e.type == "tool_call" for e in events) == 3
    # The planner was told what was found; the executor got the new plan in a message of its own.
    assert "the same tool call was made 3 times in a row" in user_prompts(script.requests[4][1])[-1]
    last = script.requests[5][1]
    assert user_prompts(last)[-1].startswith("[context: the plan was revised]")
    assert "Revised plan:\n1. do the work\n2. report" in user_prompts(last)[-1]

    # Two identical calls are not a loop.
    script = Script(*[call("list_files", **LIST)] * 2, text("done"))
    async with harness(make_settings(tmp_path / "two", safety="sandboxed"), script) as h:
        values = await h.run()
        assert values["replans"] == 0 and decisions(await h.events()) == ["continue"]

    # Nor are three different ones.
    script = Script(*[call("list_files", path=p) for p in (".", "a", "b")], text("done"))
    async with harness(make_settings(tmp_path / "varied", safety="sandboxed"), script) as h:
        values = await h.run()
        assert values["replans"] == 0 and decisions(await h.events()) == ["continue"]

    # A repeated write in the safe tier: the third proposal is not even put to the human.
    same = dict(path="a.txt", content="same\n")
    script = Script(*[call("write_file", **same)] * 3, text("done"))
    asked: list[dict[str, Any]] = []
    async with harness(make_settings(tmp_path / "write", safety="safe"), script) as h:
        values = await h.run(approver=approve_all(asked))
        events = await h.events()
    assert values["status"] == "done" and values["replans"] == 1
    assert len(asked) == 2 and decisions(events) == ["continue", "continue", "replan", "continue"]
    assert sum(e.type == "tool_call" for e in events) == 2  # the third write never ran
    # The dropped call was closed, so the conversation the model sees is well-formed.
    closing = [p for m in work_requests(script)[-1][1] for p in m.parts if p.part_kind == "tool-return"][-1]
    assert "Not run: the monitor stopped this step" in str(closing.content)


async def test_p05_d03_the_same_test_failures_with_no_workspace_change_trigger_replan(tmp_path):
    assert NO_PROGRESS_STEPS == 2
    assert failure_signature("1 failed in 0.13s") == failure_signature("1 failed in 0.23s")
    assert failure_signature("FAILED a") != failure_signature("FAILED b")

    # The model says "fixed" twice without changing anything, then really fixes it after the replan.
    script = Script(text("done"), text("fixed it"), text("fixed it now"),
                    call("write_file", path="calc.py", content="def add(a, b):\n    return a + b\n"),
                    text("really fixed"))
    sandbox = FakeSandbox(passes=lambda ws: (ws / "calc.py").is_file())
    settings = replace(make_settings(tmp_path / "stuck", safety="sandboxed"), test_command="run-the-tests")
    async with harness(settings, script, sandbox=sandbox) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "done" and values["replans"] == 1 and values["result"] == "really fixed"
    assert sandbox.commands == ["run-the-tests"] * 3
    assert decisions(events) == ["continue", "continue", "replan", "continue"]
    monitors = [e for e in events if e.type == "monitor"]
    assert fired(monitors[2]) == {"no_progress": 2}
    assert "failed the same way 2 times in a row and the workspace did not change" in monitors[2].data["findings"][0]
    assert not fired(monitors[1])  # one failure is not yet a pattern
    assert nodes(events) == [
        "RecallMemory", "Plan", "Execute", "Monitor", "TestAndVerify", "Execute", "Monitor", "TestAndVerify",
        "Execute", "Monitor", "Plan", "Execute", "Monitor", "TestAndVerify", "Reflect"]
    assert len(values["verify_log"]) == 2 and len({v["tree"] for v in values["verify_log"]}) == 1

    # The same failures while the workspace does change are not "no progress".
    script = Script(text("done"),
                    call("write_file", path="try1.py", content="1\n"), text("tried one thing"),
                    call("write_file", path="try2.py", content="2\n"), text("tried another"),
                    call("write_file", path="try3.py", content="3\n"), text("and another"))
    sandbox = FakeSandbox()
    settings = replace(make_settings(tmp_path / "trying", safety="sandboxed", max_tool_retries=3),
                       test_command="run-the-tests")
    async with harness(settings, script, sandbox=sandbox) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "tests_failed" and values["replans"] == 0
    assert set(decisions(events)) == {"continue"}
    assert len({v["tree"] for v in values["verify_log"]}) == len(values["verify_log"]) == 4


async def stuck_until_asked(tmp_path, *after: Any, max_replans: int = 1):
    """A model that loops, replans once, loops again: the Monitor then asks the human."""
    script = Script(*[call("list_files", **LIST)] * 6, *after, plans=[PLAN_WITH_ASSESSMENT] * 2)
    settings = make_settings(tmp_path, safety="sandboxed", max_replans=max_replans)
    return script, settings


async def test_p05_d04_reaching_max_replans_triggers_ask_human_and_the_run_pauses(tmp_path):
    script, settings = await stuck_until_asked(tmp_path / "one")
    async with harness(settings, script) as h:
        values = await h.run()  # nobody answers
        events = await h.events()
        state = await h.state()
        assert values["status"] == "awaiting_approval" and values["replans"] == 1
        assert state.next == ("AskHuman",)
        (pending,) = [i.value["calls"] for t in state.tasks for i in t.interrupts]
        assert decisions(events) == ["replan", "ask_human"]
        asked = [e for e in events if e.type == "monitor"][-1]
        assert fired(asked) == {"repeated_tool_call": 3}
        assert asked.data["replans"] == asked.data["max_replans"] == 1
        assert "replan limit (1) is reached" in asked.data["reason"]

        # A specific question, with the unknowns the model listed.
        (question,) = pending
        assert question["kind"] == "question" and question["tool"] == "ask_human" and question["needs_approval"]
        said = question["args"]["question"]
        assert "the same tool call was made 3 times in a row" in said and "list_files" in said
        assert "already replanned 1 time(s), which is the limit" in said
        assert question["args"]["unknowns"] == ["which module holds the parser"]
        assert [e.data["question"] for e in events if e.type == "ask_human"] == [said]
        assert any(line.startswith("[question] The run is stuck") for line in h.lines)

        # Paused means paused: no model call was made after the question.
        assert script.calls == 2 + 6 and events[-1].type == "run_end"
        assert events[-1].data["status"] == "awaiting_approval"
        # A resume with no answer changes nothing.
        again = await h.resume()
        assert again["status"] == "awaiting_approval" and script.calls == 8

    # With MAX_REPLANS=0 the first stuck step goes straight to the human.
    script = Script(*[call("list_files", **LIST)] * 3)
    async with harness(make_settings(tmp_path / "zero", safety="sandboxed", max_replans=0), script) as h:
        values = await h.run()
        assert values["status"] == "awaiting_approval" and values["replans"] == 0
        assert decisions(await h.events()) == ["ask_human"]


async def test_p05_d05_answering_resumes_with_the_answer_in_a_context_message_not_at_index_0(tmp_path):
    answer = "Stop listing files. Read README.md and report what it says."

    async def answering(pending):
        return {pending[0]["tool_call_id"]: {"decision": "answer", "answer": answer}}

    script, settings = await stuck_until_asked(tmp_path / "answer", text("done as told"))
    async with harness(settings, script) as h:
        await h.run()
        values = await h.resume(approver=answering)
        events = await h.events()
    assert values["status"] == "done" and values["result"] == "done as told"
    assert [(e.data["decision"], e.data["answer"]) for e in events if e.type == "human_answer"] == [("answer", answer)]

    first = next(messages for role, messages in script.requests if role == "executor")
    # (The very last request is the Phase 8 reflection call; the executor's is the one before it.)
    role, last = [request for request in script.requests if request[0] != "reflector"][-1]
    assert role == "executor"
    # Index 0 is the same system prompt as on the first call, and holds nothing of the answer.
    assert last[0].parts[0].part_kind == "system-prompt"
    assert last[0].parts[0].content == first[0].parts[0].content
    assert all(answer not in str(getattr(part, "content", "")) for part in last[0].parts)
    assert [p.part_kind for m in last for p in m.parts].count("system-prompt") == 1
    # The answer is in the last request sent, in a user message of its own
    # (it follows the result of the last tool call, which is a separate part).
    holding = [index for index, m in enumerate(last) if any(answer in str(getattr(p, "content", "")) for p in m.parts)]
    assert holding == [len(last) - 1] and holding[0] > 0
    part = last[-1].parts[-1]
    assert [p.part_kind for p in last[-1].parts if answer in str(getattr(p, "content", ""))] == ["user-prompt"]
    assert part.part_kind == "user-prompt" and part.content.startswith("[context: answer from the user]")
    assert "The run is stuck" in part.content  # the question it answers
    # The executor went on from there; the planner was not called again.
    assert [r for r, _ in script.requests].count("planner") == 2

    # Stopping instead ends the run with a clear status.
    async def stopping(pending):
        return {pending[0]["tool_call_id"]: {"decision": "stop"}}

    script, settings = await stuck_until_asked(tmp_path / "stop")
    async with harness(settings, script) as h:
        await h.run()
        values = await h.resume(approver=stopping)
        assert values["status"] == "monitor_stop" and "stopped by the user at the monitor's question" in values["result"]
        assert (await h.state()).next == () and script.calls == 8

    # An empty answer is not an answer.
    async def empty(pending):
        return {pending[0]["tool_call_id"]: {"decision": "answer", "answer": "   "}}

    script, settings = await stuck_until_asked(tmp_path / "empty")
    async with harness(settings, script) as h:
        await h.run()
        with pytest.raises(ValueError, match="answer to question .* is empty"):
            await h.resume(approver=empty)

    # The CLI prompt answers the same question.
    script, settings = await stuck_until_asked(tmp_path / "cli", text("done from the cli"))
    from app.main import cli_approver

    prompts: list[str] = []

    def read(prompt: str) -> str:
        prompts.append(prompt)
        return answer

    async with harness(settings, script) as h:
        await h.run()
        values = await h.resume(approver=cli_approver(read, lambda line: None))
        assert values["status"] == "done" and prompts == ["  your answer (or 'stop' to end the run): "]
        assert answer in user_prompts(work_requests(script)[-1][1])[-1]


async def test_p05_d06_with_metacognition_off_there_is_no_monitor_and_no_self_assessment(tmp_path, monkeypatch):
    off = replace(make_settings(tmp_path / "off", safety="sandboxed", max_steps=6), metacognition="off")
    # The model offers self-assessment lines anyway, and loops: neither is acted on.
    script = Script(call("list_files", **LIST), repeat_last=True, plans=[PLAN_WITH_ASSESSMENT])
    async with harness(off, script) as h:
        drawn = h.graph.get_graph()
        # AskHuman stays (Phase 6): a refusal with no model left to try pauses there in every mode.
        assert set(drawn.nodes) == {"__start__", "__end__", "RecallMemory", "Plan", "Execute", "ApprovalGate",
                                    "TestAndVerify", "Reflect", "AskHuman"}
        assert "Monitor" not in drawn.draw_mermaid()
        values = await h.run()
        events = await h.events()
    assert values["status"] == "max_steps"  # the loop ran to the limit: nothing watched it
    assert "Monitor" not in nodes(events) and not decisions(events)
    assert values["plan_assessment"] is None and values["result_assessment"] is None
    assert values["replans"] == 0 and values["verify_log"] == []
    # The planner's reply was read as steps only: its extra lines were not interpreted.
    assert values["plan"] == ["look at the files", "write the fix"]
    # The prompts ask for nothing of the kind.
    for role, messages in script.requests:
        assert messages[0].parts[0].content == ROLE_INSTRUCTIONS[role]

    # The output types themselves carry no such fields.
    model = Script(text("all done\nConfidence: 0.9"), plans=[PLAN_WITH_ASSESSMENT, PLAN_WITH_ASSESSMENT]).model
    plain = (await build_planner(model, "open", 1).run("task")).output
    assert type(plain) is Plan and set(type(plain).model_fields) == {"steps"}
    assessed = (await build_planner(model, "open", 1, assess=True).run("task")).output
    assert type(assessed) is AssessedPlan and assessed.confidence == 0.6
    assert assessed.steps == ["look at the files", "write the fix"]
    assert assessed.assumptions == ["the project uses pytest", "Python 3.12"]
    assert assessed.unknowns == ["which module holds the parser"]
    said = (await build_executor(Script(text("all done\nConfidence: 0.9")).model, "open", 1).run("go", deps=None)).output
    assert said == "all done\nConfidence: 0.9"  # plain text, untouched
    report = (await build_executor(Script(text("all done\nConfidence: 0.9")).model, "open", 1, assess=True)
              .run("go", deps=None)).output
    assert type(report) is Report and report.summary == "all done" and report.confidence == 0.9

    # A reply without the lines invents nothing.
    assert split_assessment("1. a\n2. b") == ("1. a\n2. b", {"confidence": None, "assumptions": [], "unknowns": []})
    assert split_assessment("ok\nConfidence: 80%\nUnknowns:\n- one\n- two\nAssumptions: none")[1] == {
        "confidence": 0.8, "assumptions": [], "unknowns": ["one", "two"]}

    # The flag: off and light are accepted, full arrives later, anything else is an error.
    monkeypatch.chdir(tmp_path)
    for name in ("BASE_URL", "MODEL", "API_KEY", "CONTEXT_WINDOW", "DATA_DIR", "MAX_REPLANS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("MODEL", "m")
    monkeypatch.setenv("CONTEXT_WINDOW", "8000")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "cli-data"))
    out: list[str] = []
    cli_script = Script(text("done by cli"))
    assert await run_cli(["--metacognition", "off", "--safety", "sandboxed", "--thread-id", "c1", "do it"],
                         write=out.append, model=cli_script.model) == 0
    assert not any("Monitor" in line for line in out) and any("[node] Execute" in line for line in out)
    out.clear()
    assert await run_cli(["--metacognition", "full", "x"], write=out.append) != 0
    assert out == ["error: --metacognition full: not available yet"]
    out.clear()
    assert await run_cli(["--metacognition", "loud", "x"], write=out.append) != 0
    assert out == ["error: --metacognition: unknown value 'loud'"]


async def test_p05_d07_in_light_the_monitor_makes_no_model_call(tmp_path):
    script, settings = await stuck_until_asked(tmp_path, text("done"))
    assert settings.metacognition == "light"

    async def answering(pending):
        return {pending[0]["tool_call_id"]: {"decision": "answer", "answer": "just finish"}}

    async with harness(settings, script) as h:
        await h.run()
        values = await h.resume(approver=answering)
        events = await h.events()
    assert values["status"] == "done"
    assert decisions(events) == ["replan", "ask_human", "continue"]  # the Monitor ran three times

    # Every request the model received is a planner or executor request that the run accounts for.
    calls = [e for e in events if e.type == "model_call"]
    # (Since Phase 8 the Reflect node asks for a lesson after a run that replanned: one more call.)
    assert script.calls == len(calls) == values["step_count"] == 2 + 6 + 1 + 1
    assert [e.data["role"] for e in calls] == [role for role, _ in script.requests]
    assert {e.data["role"] for e in calls} == {"planner", "executor", "reflector"}

    # And none of them happened inside the Monitor or the question node.
    current = None
    inside: dict[str, int] = {}
    for event in events:
        if event.type == "node":
            current = event.data["name"]
        elif event.type == "model_call":
            inside[current] = inside.get(current, 0) + 1
    assert inside == {"Plan": 2, "Execute": 7, "Reflect": 1}
    # A replan is counted, and it costs exactly the planner's call.
    assert values["replans"] == 1 and values["cost"]["local_calls"] == 10  # 9, and the reflection call
