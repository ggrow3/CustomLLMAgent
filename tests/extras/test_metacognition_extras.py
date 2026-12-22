"""The per-run metacognition extras (`metacognition.md` G7): predict, ledger, confidence,
retrospective and sources. Each is off until a run switches it on, and each names where it
comes from in the repository."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from playwright.async_api import expect
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

from app import metacognition as meta
from app.config import ConfigError, _threshold
from app.policy import ROLE_INSTRUCTIONS
from app.runs import UsageError
from app.sandbox import SandboxResult
from client.agent_client import AgentClient
from tests.conftest import Script, call, harness, make_settings, text
from tests.phase08.support import phase8_settings
from tests.phase13.support import api_routes, local, remote
from tests.ui.kit import ui

REPO = Path(__file__).resolve().parents[2]
EXTRAS = ("predict", "ledger", "confidence", "retrospective", "sources")
ADDED = re.compile(r"\bmeta-added\b")
SURE = "\nConfidence: 0.9\nAssumptions: none\nUnknowns: none"
UNSURE = "\nConfidence: 0.2\nAssumptions: none\nUnknowns: none"
PLAN = "1. look at the files\n2. write the fix"
PLAN_WITH_LEDGER = (PLAN + "\nConfidence: 0.8\nAssumptions: the project uses pytest; the parser is one file\n"
                    "Unknowns: which module holds the parser")


def say(said: str, tool: str, **args: Any) -> ModelResponse:
    """A reply that says something and makes a tool call."""
    return ModelResponse(parts=[TextPart(said), ToolCallPart(tool, args)])


def nodes(events) -> list[str]:
    return [e.data["name"] for e in events if e.type == "node"]


def of(events, kind: str) -> list[dict[str, Any]]:
    return [e.data for e in events if e.type == kind]


def roles(script: Script) -> list[str]:
    return [role for role, _ in script.requests]


def system(messages: list[Any]) -> str:
    return str(messages[0].parts[0].content)


def prompts(messages: list[Any]) -> str:
    """Every user prompt of a request, without the system prompt at index 0."""
    return "\n".join(str(part.content) for message in messages for part in message.parts
                     if part.part_kind == "user-prompt")


def sandboxed(tmp_path: Path, **limits: Any):
    return make_settings(tmp_path, safety="sandboxed", **limits)


def fired(monitor: dict[str, Any]) -> list[str]:
    return [signal["name"] for signal in monitor["signals"] if signal["fired"]]


class FailingTests:
    async def run(self, command, workspace, network=False, timeout=None, on_output=None):
        return SandboxResult(1, "FAILED test_calc.py::test_add - assert -1 == 3\n1 failed in 0.03s")


# --- the model ---------------------------------------------------------------


def test_the_extras_are_off_at_every_level_and_say_what_they_need():
    assert meta.FEATURES[4:] == EXTRAS
    for level in meta.MODES:
        assert not any(meta.defaults(level)[name] for name in EXTRAS)
        # A level's own features still amount to the level.
        assert meta.level_of(meta.defaults(level)) == level
    assert meta.level_of(meta.resolve("light", {"sources": True})) == "custom"

    listed = {f["id"]: f for f in meta.feature_list("light")}
    assert [f["group"] for f in listed.values()] == ["level"] * 4 + ["extra"] * 5
    assert listed["ledger"]["requires"] == ["assess"]
    assert listed["confidence"]["requires"] == ["assess", "monitor"]
    assert all(listed[name]["requires"] == [] for name in ("predict", "retrospective", "sources"))
    assert [name for name, f in listed.items() if f["extra_calls"]] == ["critic", "retrospective"]

    assert meta.resolve("light", {"ledger": True, "confidence": True, "predict": True})["confidence"] is True
    with pytest.raises(ValueError, match="ledger needs assess to be on"):
        meta.resolve("light", {"ledger": True, "assess": False})
    with pytest.raises(ValueError, match="confidence needs assess and monitor to be on"):
        meta.resolve("off", {"confidence": True})
    with pytest.raises(ValueError, match="confidence needs monitor to be on"):
        meta.resolve("light", {"confidence": True, "monitor": False})
    # Predicting without the Monitor is allowed: it records and nothing acts on it.
    assert meta.resolve("off", {"predict": True, "retrospective": True, "sources": True})["predict"] is True


def test_every_feature_names_a_source_that_exists_in_the_repository():
    spec = (REPO / "spec" / "metacognition.md").read_text("utf-8")
    for feature in meta.feature_list("light"):
        source = feature["source"]
        path, _, sections = source["spec"].partition(" ")
        assert (REPO / path).is_file(), source
        for section in sections.split(", "):
            assert f"\n## {section}. " in spec, f"{feature['id']}: {section} is not a section of {path}"
        assert source["code"], feature["id"]
        for file in source["code"]:
            assert (REPO / file).is_file(), f"{feature['id']}: {file} does not exist"
        assert f"`{feature['id']}`" in spec or f"**{feature['id']}.**" in spec
    # The section the extras point at lists every feature.
    g7 = spec.split("\n## G7. ")[1]
    assert all(f"`{name}`" in g7 for name in meta.FEATURES)


def test_the_parsers_read_what_a_model_writes_and_infer_nothing():
    reply = ("**Outcome:** surprised - the folder was empty\nI will write the file.\n"
             "- Expect: a.txt exists afterwards\nLedger: A1 confirmed; a2 contradicted - it uses unittest; "
             "U1 resolved: parser.py; A9 maybe; U2 confirmed")
    assert meta.read_expectation(reply) == {
        "expect": "a.txt exists afterwards", "outcome": "surprised", "why": "the folder was empty"}
    assert meta.read_expectation("Outcome: As expected.") == {"expect": None, "outcome": "as expected", "why": ""}
    assert meta.read_expectation("I looked around.") == {"expect": None, "outcome": None, "why": ""}
    assert meta.strip_extras(reply) == "I will write the file."
    assert meta.strip_extras("Expect: x") == "Expect: x"  # never an empty result

    entries = meta.ledger_entries({"assumptions": ["uses pytest", "one file"], "unknowns": ["which module"]}, [], 0)
    assert [(e["id"], e["kind"], e["status"]) for e in entries] == [
        ("A1", "assumption", "open"), ("A2", "assumption", "open"), ("U1", "unknown", "open")]
    marked = meta.apply_ledger(entries, meta.parse_ledger(reply))
    assert [(e["id"], e["status"], e["note"]) for e in marked] == [
        ("A1", "confirmed", ""), ("A2", "contradicted", "it uses unittest"), ("U1", "resolved", "parser.py")]
    # An unknown cannot be "confirmed": a mark of the wrong kind changes nothing.
    assert meta.apply_ledger(entries, {"U1": ("confirmed", "")})[2]["status"] == "open"
    # A replan keeps what is there and numbers on from it.
    more = meta.ledger_entries({"assumptions": ["uses pytest", "has a CLI"], "unknowns": []}, marked, 1)
    assert [e["id"] for e in more] == ["A1", "A2", "U1", "A3"] and more[0]["status"] == "confirmed"
    assert meta.ledger_note(more) == "Assumptions and unknowns to check as you work:\nA3 (assumption): has a CLI"
    assert meta.ledger_note(marked) == ""


def test_confidence_is_acted_on_once_and_not_for_a_model_that_does_not_track():
    state = {"plan_assessment": {"confidence": 0.2}, "result_assessment": {"confidence": 0.9}, "replans": 0}

    def planner(checks: dict[str, Any] | None, **more: Any):
        return next(s for s in meta.signals(state | more, [], checks) if s.name == "planner_confidence")

    # Without the extra the signal is reported and never fires, as before.
    assert planner(None).fired is False and planner(None).limit is None
    on = {"confidence": True, "threshold": 0.5, "flagged": {}}
    low = planner(on)
    assert low.fired and low.value == 0.2 and low.limit == 0.5
    assert low.detail == "the planner reported confidence 0.2 in its plan, below the threshold (0.5)"
    assert not planner(on | {"threshold": 0.2}).fired  # at the threshold is not below it
    assert not planner(on, confidence_acted=["planner:0"]).fired
    assert planner(on, confidence_acted=["planner:0"], replans=1).fired  # a new plan is a new report
    flagged = planner(on | {"flagged": {"planner": True}})
    assert not flagged.fired and "has not tracked its results" in flagged.detail
    assert not planner(on, plan_assessment={"confidence": None}).fired

    assert _threshold({}, 0.5) == 0.5 and _threshold({"CONFIDENCE_THRESHOLD": "0.35"}, 0.5) == 0.35
    with pytest.raises(ConfigError, match="between 0 and 1"):
        _threshold({"CONFIDENCE_THRESHOLD": "2"}, 0.5)


def test_files_used_counts_reads_searches_and_writes_per_path():
    def event(n: int, tool: str, **args: Any):
        return SimpleNamespace(id=n, type="tool_call", data={"tool": tool, "args": args})

    events = [
        event(3, "list_files", path="."), event(5, "read_file", path="calc.py"),
        event(7, "search", pattern="def add", path="."), event(9, "write_file", path="calc.py", content="x"),
        event(11, "apply_patch", path="calc.py", diff="..."), event(13, "read_file", path="notes/todo.md"),
        event(15, "run_shell", command="pytest"), SimpleNamespace(id=16, type="tool_result", data={"tool": "read_file"}),
        event(17, "read_file", path="calc.py"),
    ]
    assert meta.files_used(events) == [
        {"path": "calc.py", "reads": 2, "searches": 0, "writes": 2, "first_event": 5},
        {"path": ".", "reads": 0, "searches": 1, "writes": 0, "first_event": 7},
        {"path": "notes/todo.md", "reads": 1, "searches": 0, "writes": 0, "first_event": 13},
    ]


# --- a run that switches nothing on ------------------------------------------


async def test_a_run_without_extras_asks_for_and_records_none_of_it(tmp_path):
    script = Script(say("Expect: files", "list_files", path="."), text("Outcome: as expected\ndone" + UNSURE),
                    plans=[PLAN + UNSURE])
    async with harness(sandboxed(tmp_path), script) as h:
        values = await h.run()
        events = await h.events()
    assert values["status"] == "done" and roles(script) == ["planner", "executor", "executor"]
    executor = system(script.requests[1][1])
    assert executor == ROLE_INSTRUCTIONS["executor"] + meta.ASSESSMENT_INSTRUCTIONS
    assert "Expect:" not in executor and "Ledger:" not in executor
    for kind in ("expectation", "ledger", "retrospective"):
        assert not of(events, kind)
    for key in ("expectations", "ledger", "retrospective", "confidence_acted", "plan_check"):
        assert not values.get(key)
    # Low confidence is reported and nothing acts on it.
    assert values["replans"] == 0 and nodes(events).count("Monitor") == 1
    assert values["result"] == "Outcome: as expected\ndone"  # nothing is stripped either


# --- predict -----------------------------------------------------------------


def surprised_twice() -> Script:
    return Script(
        say("Expect: the folder holds a.txt", "list_files", path="."),
        say("Outcome: surprised - the folder is empty\nExpect: the file is written", "write_file",
            path="a.txt", content="x\n"),
        text("Outcome: surprised - the file already had other content\nI wrote a.txt." + SURE),
        text("Looked again; a.txt is right." + SURE),
    )


async def test_predict_records_each_pair_and_two_surprises_send_the_work_back(tmp_path):
    script = surprised_twice()
    async with harness(sandboxed(tmp_path), script) as h:
        values = await h.run(metacognition={"predict": True})
        events = await h.events()
    assert values["status"] == "done" and values["replans"] == 1
    assert system(script.requests[1][1]) == (
        ROLE_INSTRUCTIONS["executor"] + meta.ASSESSMENT_INSTRUCTIONS + meta.PREDICT_INSTRUCTIONS)
    assert "Expect:" not in system(script.requests[0][1])  # the planner is not asked

    assert [(e["phase"], e.get("expect"), e.get("outcome")) for e in of(events, "expectation")] == [
        ("expect", "the folder holds a.txt", None),
        ("outcome", "the folder holds a.txt", "surprised"),
        ("expect", "the file is written", None),
        ("outcome", "the file is written", "surprised"),
    ]
    assert [(r["tools"], r["outcome"], r["why"]) for r in values["expectations"]] == [
        (["list_files"], "surprised", "the folder is empty"),
        (["write_file"], "surprised", "the file already had other content"),
    ]
    first, second = of(events, "monitor")
    assert first["decision"] == "replan" and fired(first) == ["surprises"]
    assert first["findings"] == ["the last 2 tool results were not what the executor said it expected"]
    # The surprises belonged to the old plan: under the new one the count starts again.
    assert second["decision"] == "continue" and fired(second) == []
    # A replan makes the run eventful, so a lesson is asked for at the end as before.
    assert roles(script) == ["planner", "executor", "executor", "executor", "planner", "executor", "reflector"]
    # The lines are records, not the result.
    assert values["result"] == "Looked again; a.txt is right."


async def test_predict_without_the_monitor_records_and_does_not_replan(tmp_path):
    script = surprised_twice()
    async with harness(sandboxed(tmp_path), script) as h:
        values = await h.run(metacognition={"predict": True, "monitor": False})
        events = await h.events()
    assert values["status"] == "done" and values["replans"] == 0
    assert "Monitor" not in nodes(events) and roles(script).count("planner") == 1
    assert meta.expectation_tally(values["expectations"]) == {
        "calls": 2, "stated": 2, "as_expected": 0, "surprised": 2}
    assert values["result"] == "I wrote a.txt."


async def test_predict_records_a_missing_line_as_not_stated(tmp_path):
    script = Script(call("list_files", path="."), say("Outcome: as expected", "read_file", path="a.txt"),
                    text("done" + SURE))
    async with harness(sandboxed(tmp_path), script) as h:
        (h.workspace()).mkdir(parents=True, exist_ok=True)
        values = await h.run(metacognition={"predict": True})
        events = await h.events()
    assert [(r["expect"], r["outcome"]) for r in values["expectations"]] == [(None, "as expected"), (None, None)]
    assert values["replans"] == 0 and fired(of(events, "monitor")[0]) == []


# --- ledger ------------------------------------------------------------------


async def test_ledger_follows_the_plans_assumptions_and_unknowns_through_the_run(tmp_path):
    script = Script(call("list_files", path="."),
                    text("Fixed it.\nLedger: A1 confirmed; U1 resolved - parser.py" + SURE),
                    plans=[PLAN_WITH_LEDGER])
    async with harness(sandboxed(tmp_path), script) as h:
        values = await h.run(metacognition={"ledger": True})
        events = await h.events()
    assert values["status"] == "done" and values["result"] == "Fixed it."
    assert [(e["id"], e["text"], e["status"], e["note"]) for e in values["ledger"]] == [
        ("A1", "the project uses pytest", "confirmed", ""),
        ("A2", "the parser is one file", "open", ""),  # not mentioned: it stays open
        ("U1", "which module holds the parser", "resolved", "parser.py"),
    ]
    opened, reported = of(events, "ledger")
    assert opened["why"] == "plan" and {e["status"] for e in opened["entries"]} == {"open"}
    assert reported["why"] == "report"

    first = script.requests[1][1]
    assert system(first) == ROLE_INSTRUCTIONS["executor"] + meta.ASSESSMENT_INSTRUCTIONS + meta.LEDGER_INSTRUCTIONS
    # The entries are in a message of their own, never in the system prompt.
    assert "the project uses pytest" not in system(first)
    assert "A1 (assumption): the project uses pytest" in prompts(first)
    assert "U1 (unknown): which module holds the parser" in prompts(first)


async def test_ledger_is_refused_without_self_assessment(tmp_path):
    script = Script(text("done"))
    async with harness(sandboxed(tmp_path), script) as h:
        with pytest.raises(UsageError, match="ledger needs assess to be on"):
            await h.run(metacognition={"ledger": True, "assess": False})
    assert script.calls == 0


# --- confidence --------------------------------------------------------------


async def test_a_plan_its_author_doubts_is_replanned_before_anything_runs(tmp_path):
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done" + SURE),
                    plans=[PLAN + UNSURE, "1. a better plan\n2. report" + SURE])
    async with harness(sandboxed(tmp_path), script) as h:
        values = await h.run(metacognition={"confidence": True})
        events = await h.events()
    assert values["status"] == "done" and values["replans"] == 1
    assert values["plan"] == ["a better plan", "report"]
    # The Monitor looks at the plan before the first step, and nothing was run on the doubted plan.
    assert nodes(events)[:5] == ["RecallMemory", "Plan", "Monitor", "Plan", "Execute"]
    assert roles(script) == ["planner", "planner", "executor", "executor", "reflector"]
    first = of(events, "monitor")[0]
    assert first["decision"] == "replan" and fired(first) == ["planner_confidence"]
    assert values["confidence_acted"] == ["planner:0"]
    assert "below the threshold (0.5)" in prompts(script.requests[1][1])
    # The executor starts from the task and the revised plan.
    assert "a better plan" in prompts(script.requests[2][1]) and "write the file" in prompts(script.requests[2][1])


async def test_low_confidence_asks_the_human_once_the_replan_limit_is_reached(tmp_path):
    script = Script(text("done" + SURE), plans=[PLAN + UNSURE, PLAN + UNSURE])
    async with harness(sandboxed(tmp_path, max_replans=1), script) as h:
        values = await h.run(metacognition={"confidence": True})
        events = await h.events()
    assert values["status"] == "awaiting_approval" and roles(script) == ["planner", "planner"]
    assert [m["decision"] for m in of(events, "monitor")] == ["replan", "ask_human"]
    assert "confidence 0.2 in its plan" in values["question"]["question"]
    assert nodes(events)[-1] == "AskHuman" and values["confidence_acted"] == ["planner:0", "planner:1"]


async def test_a_doubted_result_is_replanned_once_and_the_threshold_is_a_setting(tmp_path):
    def script() -> Script:
        return Script(text("did it" + UNSURE), text("did it properly" + SURE), plans=[PLAN + SURE, PLAN + SURE])

    doubted = script()
    async with harness(sandboxed(tmp_path / "a"), doubted) as h:
        values = await h.run(metacognition={"confidence": True})
        events = await h.events()
    assert values["status"] == "done" and values["replans"] == 1 and values["result"] == "did it properly"
    first, second = of(events, "monitor")
    assert first["decision"] == "replan" and fired(first) == ["executor_confidence"]
    assert second["decision"] == "continue"
    assert "Plan" not in nodes(events)[2:3]  # a plan at 0.9 goes straight to Execute
    assert nodes(events)[:3] == ["RecallMemory", "Plan", "Execute"]

    # With the threshold at 0.1, 0.2 is not low.
    lenient = script()
    async with harness(sandboxed(tmp_path / "b", confidence_threshold=0.1), lenient) as h:
        values = await h.run(metacognition={"confidence": True})
    assert values["replans"] == 0 and values["result"] == "did it" and roles(lenient) == ["planner", "executor"]


# --- retrospective -----------------------------------------------------------


async def test_retrospective_is_one_call_after_the_run_given_facts_only(tmp_path):
    secret = "the launch code is 7421"
    script = Script(call("write_file", path="a.txt", content=secret + "\n"), call("read_file", path="a.txt"),
                    text("done" + SURE))
    script.retros = ["WORKED: one write, no retries\nDID NOT WORK: none\nNEXT TIME: none"]
    async with harness(sandboxed(tmp_path), script) as h:
        values = await h.run(task="write the secret note", metacognition={"retrospective": True})
        events = await h.events()
    assert values["status"] == "done" and roles(script)[-1] == "retrospector"
    assert roles(script).count("retrospector") == 1 and "reflector" not in roles(script)  # a clean run has no lesson
    assert values["retrospective"].startswith("WORKED: one write, no retries")
    (written,) = of(events, "retrospective")
    assert written["text"] == values["retrospective"]

    asked = script.requests[-1][1]
    assert system(asked) == ROLE_INSTRUCTIONS["retrospector"]
    given = prompts(asked)
    assert "Outcome: done" in given and "Tool calls: read_file x1, write_file x1" in given
    # Never the task, a file or a tool result.
    assert secret not in given and "write the secret note" not in given and "a.txt" not in given
    # It counts toward the step limit like any model call.
    assert values["step_count"] == 5


async def test_retrospective_is_skipped_at_the_step_limit_and_follows_a_lesson(tmp_path):
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done" + SURE))
    async with harness(sandboxed(tmp_path / "limit", max_steps=3), script) as h:
        values = await h.run(metacognition={"retrospective": True})
        events = await h.events()
    assert values["status"] == "done" and not values.get("retrospective")
    assert "retrospector" not in roles(script)
    assert [c["action"] for c in of(events, "control")] == ["retrospective skipped"]

    # After a failed run the lesson is written first, then the retrospective, with the ledger's counts.
    settings = replace(phase8_settings(tmp_path / "failed", safety="sandboxed", max_tool_retries=2),
                       test_command="run-the-tests")
    failing = Script(text("nothing to change\nLedger: A1 contradicted - it uses unittest" + SURE), repeat_last=True,
                     plans=[PLAN_WITH_LEDGER] * 5)
    failing.lessons = ["LESSON: Read the assertion message before editing again."]
    async with harness(settings, failing, sandbox=FailingTests()) as h:
        values = await h.run(task="make the tests pass", metacognition={"retrospective": True, "ledger": True})
    assert values["status"] == "tests_failed"
    assert roles(failing)[-2:] == ["reflector", "retrospector"]
    given = prompts(failing.requests[-1][1])
    assert "Outcome: tests_failed" in given
    assert "Assumptions in the plan: 1 contradicted, 1 open" in given and "Unknowns in the plan: 1 open" in given
    assert "pytest" not in given and "unittest" not in given  # counts, never the entries' words
    assert values["retrospective"].startswith("WORKED:")


# --- the API -----------------------------------------------------------------


def reads_and_writes() -> Script:
    return Script(call("list_files", path="."), call("write_file", path="calc.py", content="def add(a, b):\n"),
                  call("read_file", path="calc.py"), call("search", pattern="def add", path="."),
                  call("read_file", path="calc.py"), text("done" + SURE))


async def test_the_api_lists_sources_and_the_files_a_run_used(tmp_path):
    script = reads_and_writes()
    script.executor += reads_and_writes().executor
    async with local(tmp_path, script, safety="sandboxed") as (box, me):
        assert ("GET", "/api/v1/threads/{thread_id}/files-used") in api_routes(box.served.app)
        schema = (await me.get("/openapi.json")).json()
        assert schema["paths"]["/api/v1/threads/{thread_id}/files-used"]["get"]["x-scope"] == "read"
        listed = (await me.get("/metacognition")).json()["features"]
        assert listed == meta.feature_list("light")
        assert {f["id"]: f["source"]["spec"] for f in listed}["monitor"] == "spec/metacognition.md G2, G3"

        refused = await me.post("/threads", {"task": "x", "safety": "sandboxed",
                                             "metacognition": {"confidence": True, "monitor": False}})
        assert refused.status_code == 400 and "confidence needs monitor" in refused.json()["error"]

        on = (await me.post("/threads", {"task": "add a function", "safety": "sandboxed",
                                         "metacognition": {"sources": True, "retrospective": True}})).json()["thread_id"]
        seen = await box.wait(me, on, "done")
        assert seen["metacognition_features"]["sources"] is True and seen["retrospective"].startswith("WORKED:")
        assert seen["ledger"] is None and seen["expectations"] is None
        used = (await me.get(f"/threads/{on}/files-used")).json()
        events = (await me.get(f"/threads/{on}/events")).json()["events"]
        first_write = next(e["id"] for e in events if e["type"] == "tool_call" and e["data"]["tool"] == "write_file")
        assert used["enabled"] is True and used["files"][0] == {
            "path": "calc.py", "reads": 2, "searches": 0, "writes": 1, "first_event": first_write}
        assert [(f["path"], f["searches"]) for f in used["files"][1:]] == [(".", 1)]

        off = (await me.post("/threads", {"task": "add a function", "safety": "sandboxed"})).json()["thread_id"]
        await box.wait(me, off, "done")
        assert (await me.get(f"/threads/{off}/files-used")).json() == {"enabled": False, "files": []}
        assert (await me.get("/threads/nope/files-used")).status_code == 404


async def test_files_used_is_private_to_its_owner_and_the_client_reads_it(tmp_path):
    async with remote(tmp_path, reads_and_writes(), safety="sandboxed") as r:
        alice, bob = await r.signed_in("alice"), await r.signed_in("bob")
        key = (await alice.make_key("run", "read"))["value"]
        async with AgentClient(r.base, key) as agent:
            thread_id = await agent.start_run("add a function", safety="sandboxed", metacognition={"sources": True})
            await r.wait(alice, thread_id, "done")
            assert [f["path"] for f in await agent.files_used(thread_id)] == ["calc.py", "."]
        assert (await bob.get(f"/threads/{thread_id}/files-used")).status_code == 404
        assert (await r.caller().http.get(f"/api/v1/threads/{thread_id}/files-used")).status_code == 401


# --- the UI ------------------------------------------------------------------


async def test_ui_shows_where_each_switch_comes_from_and_what_the_extras_recorded(tmp_path):
    script = Script(
        say("Expect: an empty folder", "list_files", path="."),
        say("Outcome: as expected\nExpect: the file is created", "write_file", path="calc.py",
            content="def add(a, b):\n    return a + b\n"),
        say("Outcome: surprised - the tool reported more bytes than I wrote", "read_file", path="calc.py"),
        text("Outcome: as expected\nAdded calc.py.\nLedger: A1 confirmed; A2 contradicted - there are two files; "
             "U1 resolved - calc.py" + SURE),
        plans=[PLAN_WITH_LEDGER],
    )
    script.retros = ["WORKED: the file was written in one step\nDID NOT WORK: one result was a surprise\n"
                     "NEXT TIME: read the file before writing it"]
    async with ui(tmp_path, script) as view:
        page = view.page
        await page.goto(f"{view.base}/new")
        await expect(page.get_by_test_id("meta-feature")).to_have_count(9)
        await expect(page.get_by_test_id("meta-group-level")).to_have_text("Set by the server level")
        await expect(page.get_by_test_id("meta-group-extra")).to_have_text("Extras, off until you switch them on")
        # Every switch says where it comes from: the spec section and the code.
        await expect(page.get_by_test_id("meta-source")).to_have_count(9)
        for feature in meta.feature_list("light"):
            row = page.locator(f'[data-testid="meta-feature"][data-value="{feature["id"]}"]')
            await expect(row.get_by_test_id("meta-source")).to_have_text(
                f'{feature["source"]["spec"]} · {", ".join(feature["source"]["code"])}')
        retro = page.locator('[data-testid="meta-feature"][data-value="retrospective"]')
        await expect(retro).to_contain_text("One extra model call per run")

        for name in EXTRAS:
            await expect(page.get_by_test_id(f"meta-{name}")).to_have_attribute("aria-checked", "false")
            await page.get_by_test_id(f"meta-{name}").click()
            await expect(page.get_by_test_id(f"meta-{name}")).to_have_attribute("aria-checked", "true")
        await expect(page.get_by_test_id("meta-needs")).to_have_count(0)
        await page.get_by_test_id("task-input").fill("add a calc module")
        await page.get_by_test_id("metacognition-level").evaluate("e => e.scrollIntoView({block: 'start'})")
        await view.shot("extras", "new-run-metacognition-extras")

        # Switching off what a feature needs switches it off too, and says why.
        await page.get_by_test_id("meta-assess").click()
        for name in ("ledger", "confidence"):
            await expect(page.get_by_test_id(f"meta-{name}")).to_have_attribute("aria-checked", "false")
            await expect(page.get_by_test_id(f"meta-{name}")).to_have_attribute("aria-disabled", "true")
        needs = page.locator('[data-testid="meta-feature"][data-value="ledger"]').get_by_test_id("meta-needs")
        await expect(needs).to_have_text("Needs Self-assessment switched on.")
        await page.get_by_test_id("meta-assess").click()
        for name in ("ledger", "confidence"):
            await page.get_by_test_id(f"meta-{name}").click()
            await expect(page.get_by_test_id(f"meta-{name}")).to_have_attribute("aria-checked", "true")

        await page.get_by_test_id("start-run").click()
        await page.wait_for_url("**/threads/*")
        thread_id = page.url.rsplit("/", 1)[-1].split("?")[0]
        await view.wait_status(thread_id, "awaiting_approval")  # the form starts in the safe tier
        await page.get_by_test_id("approve").click()
        await view.wait_status(thread_id, "done")
        stored = await view.h.runtime.threads.get(thread_id)
        assert all(stored.metacognition[name] for name in EXTRAS)

        await view.open_thread(thread_id)
        for name in EXTRAS:
            await expect(page.get_by_test_id(f"run-meta-{name}")).to_have_text(f"{name} on")
        entries = page.get_by_test_id("ledger-entry")
        await expect(entries).to_have_count(3)
        for entry, status in (("A1", "confirmed"), ("A2", "contradicted"), ("U1", "resolved")):
            row = page.locator(f'[data-testid="ledger-entry"][data-id="{entry}"]')
            await expect(row).to_have_attribute("data-status", status)
            await expect(row).to_contain_text(status)  # the status is a word, not a colour alone
        await expect(page.locator('[data-testid="ledger-entry"][data-id="A2"]').get_by_test_id("ledger-note")
                     ).to_have_text("there are two files")
        await expect(page.get_by_test_id("expectations-calls")).to_have_text("3")
        await expect(page.get_by_test_id("expectations-stated")).to_have_text("2")
        await expect(page.get_by_test_id("expectations-surprised")).to_have_text("1")
        used = page.get_by_test_id("file-used")
        await expect(used).to_have_count(1)
        await expect(used).to_have_attribute("data-path", "calc.py")
        await expect(used.get_by_test_id("file-used-counts")).to_have_text("1 read, 1 write")
        await expect(page.get_by_test_id("retrospective")).to_contain_text("NEXT TIME: read the file before writing it")
        await page.get_by_test_id("run-metacognition").evaluate("e => e.scrollIntoView({block: 'start'})")
        await view.shot("extras", "run-metacognition-extras")

        # The file's link opens the event where it was first used.
        await used.locator("a").click()
        await page.wait_for_url("**event=*")
        await page.goto(f"{view.base}/threads/{thread_id}?tab=result")
        await expect(page.get_by_test_id("result-retrospective")).to_contain_text("WORKED: the file was written")
        await view.shot("extras", "result-retrospective")


# --- the graph ---------------------------------------------------------------


async def test_the_graph_says_what_metacognition_adds_and_is_drawn_without_it(tmp_path):
    async with local(tmp_path, Script(text("done")), safety="sandboxed") as (box, me):
        shown = (await me.get("/graph")).json()
        assert "Monitor" in shown["nodes"] and "Monitor" in shown["mermaid"]
        layer = shown["metacognition"]
        assert layer["level"] == "light" and layer["shown"] is True and layer["removable"] is True
        assert layer["removed"] == []
        parts = {part["id"]: part for part in layer["features"]}
        assert list(parts) == list(meta.FEATURES)
        assert parts["monitor"]["nodes"] == ["Monitor"] and parts["monitor"]["inside"] == []
        assert parts["lessons"]["nodes"] == parts["retrospective"]["nodes"] == ["Reflect"]
        assert parts["assess"]["inside"] == ["Plan", "Execute"] and parts["critic"]["inside"] == ["Execute"]
        assert parts["confidence"]["inside"] == ["Plan", "Monitor"] and "Plan to Monitor" in parts["confidence"]["note"]
        assert parts["sources"]["nodes"] == parts["sources"]["inside"] == [] and "Not in the graph" in parts["sources"]["note"]
        # Each part carries the same source as the feature list, and says how to run without it.
        listed = {f["id"]: f["source"] for f in meta.feature_list("light")}
        assert {name: part["source"] for name, part in parts.items()} == listed
        assert '"metacognition": {"monitor": false}' in parts["monitor"]["how_off"]
        assert "--metacognition off" in parts["monitor"]["how_off"]
        assert parts["predict"]["how_off"].startswith("Already off unless a run switches it on")
        assert parts["critic"]["how_off"].startswith("Already off")  # light does not switch the critic on

        plain = (await me.get("/graph?metacognition=off")).json()
        assert "Monitor" not in plain["nodes"] and "Monitor" not in plain["mermaid"]
        assert plain["metacognition"]["shown"] is False and plain["metacognition"]["removed"] == ["Monitor"]
        assert set(shown["nodes"]) - set(plain["nodes"]) == {"Monitor"}
        assert plain["metacognition"]["features"] == layer["features"]  # the table does not change with the drawing
        # The drawing is the real graph of a server started with --metacognition off.
        async with harness(replace(sandboxed(tmp_path / "off"), metacognition="off"), Script(text("done"))) as off:
            assert sorted(plain["nodes"]) == sorted(
                name for name in off.graph.get_graph("coding").nodes if not name.startswith("__"))

        for mode in ("research", "writing"):
            full, without = (await me.get(f"/graph?mode={mode}")).json(), (
                await me.get(f"/graph?mode={mode}&metacognition=off")).json()
            assert without["metacognition"]["removed"] == ["Monitor"], mode
            by_id = {part["id"]: part for part in full["metacognition"]["features"]}
            assert by_id["monitor"]["nodes"] == ["Monitor"] and by_id["assess"]["inside"] == []
        refused = await me.get("/graph?metacognition=maybe")
        assert refused.status_code == 400 and "choose on or off" in refused.json()["error"]

    # A server started with off has nothing to take out, and says so.
    async with harness(replace(sandboxed(tmp_path / "plain"), metacognition="off"), Script(text("done"))) as h:
        drawn = h.graph.get_graph("coding", metacognition=False)
        assert "Monitor" not in drawn.nodes and drawn.nodes.keys() == h.graph.get_graph("coding").nodes.keys()
        assert meta.graph_parts("off", "coding", list(drawn.nodes))[1]["nodes"] == []
        assert meta.how_to_switch_off("assess", "off").startswith("Already off")


async def test_ui_graph_marks_metacognition_and_redraws_without_it(tmp_path):
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done" + SURE))
    async with ui(tmp_path, script) as view:
        page = view.page
        started = await view.post("/api/threads", {"task": "write a file", "safety": "sandboxed",
                                                   "metacognition": {"sources": True}})
        thread_id = started["body"]["thread_id"]
        await view.wait_status(thread_id, "done")
        await page.goto(f"{view.base}/threads/{thread_id}?tab=graph")
        graph = page.get_by_test_id("graph-svg")
        await expect(graph.locator('.gnode[data-node="Monitor"]')).to_have_class(ADDED)
        await expect(graph.locator('.gnode[data-node="Reflect"]')).to_have_class(ADDED)
        await expect(graph.locator(".gnode.meta-added")).to_have_count(2)
        await expect(graph.locator('.gnode[data-node="Execute"]')).not_to_have_class(
            ADDED)

        rows = page.get_by_test_id("graph-meta-feature")
        await expect(rows).to_have_count(9)
        monitor = page.locator('[data-testid="graph-meta-feature"][data-value="monitor"]')
        await expect(monitor.get_by_test_id("graph-meta-where")).to_contain_text("adds Monitor")
        await expect(monitor.get_by_test_id("graph-meta-source")).to_contain_text("spec/metacognition.md G2, G3")
        await expect(monitor.get_by_test_id("graph-meta-source")).to_contain_text("app/graphs/coding.py")
        await expect(monitor.get_by_test_id("graph-meta-off")).to_contain_text("--metacognition off")
        await expect(monitor.get_by_test_id("graph-meta-state")).to_contain_text("on for this run")
        # The state is this run's, not the server's default.
        sources = page.locator('[data-testid="graph-meta-feature"][data-value="sources"]')
        await expect(sources.get_by_test_id("graph-meta-state")).to_contain_text("on for this run")
        critic = page.locator('[data-testid="graph-meta-feature"][data-value="critic"]')
        await expect(critic.get_by_test_id("graph-meta-state")).to_contain_text("off for this run")
        await expect(critic.get_by_test_id("graph-meta-where")).to_contain_text("works inside Execute")
        await view.shot("extras", "graph-metacognition")
        await page.get_by_test_id("graph-meta").evaluate("e => e.scrollIntoView({block: 'start'})")
        await view.shot("extras", "graph-metacognition-table")

        # Switched off, the graph is drawn again without the Monitor.
        await page.get_by_test_id("graph-meta-toggle").click()
        await expect(graph).to_have_attribute("data-metacognition", "off")
        await expect(page.get_by_test_id("graph-meta-removed")).to_have_text("Monitor")
        await expect(graph.locator('.gnode[data-node="Monitor"]')).to_have_count(0)
        await expect(graph.locator('.gnode[data-node="Execute"]')).to_have_count(1)
        await expect(rows).to_have_count(9)  # the table stays: it is how to get here
        assert await page.evaluate("() => window.__graphRenders") == 2
        await view.shot("extras", "graph-without-metacognition")

        await page.get_by_test_id("graph-meta-toggle").click()
        await expect(graph.locator('.gnode[data-node="Monitor"]')).to_have_count(1)
        # A node still filters the timeline.
        await graph.locator('.gnode[data-node="Plan"]').click()
        await page.wait_for_url("**node=Plan*")


async def test_a_run_that_states_nothing_is_reported_as_such_not_as_a_failure(tmp_path):
    # What a small model did for real: tool calls with no Expect line, and an empty Ledger line.
    script = Script(call("write_file", path="a.txt", content="x\n"),
                    text("Wrote a.txt.\nLedger: none confirmed; none resolved - none" + SURE), plans=[PLAN + SURE])
    async with harness(sandboxed(tmp_path), script) as h:
        values = await h.run(metacognition={"predict": True, "ledger": True, "retrospective": True})
        events = await h.events()
    assert values["status"] == "done" and values["result"] == "Wrote a.txt."
    assert values["ledger"] == [] and [e["why"] for e in of(events, "ledger")] == ["plan"]
    assert "write no Ledger line" in system(script.requests[1][1])
    assert "A1" not in prompts(script.requests[1][1])  # no list is handed over when there is nothing on it
    assert meta.expectation_tally(values["expectations"])["stated"] == 0
    given = prompts(script.requests[-1][1])
    assert "did not, so no result could be compared" in given and "surprises" not in given
