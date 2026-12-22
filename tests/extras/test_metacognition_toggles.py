"""Metacognition features switched per run: the level gives the defaults, a run can change each one."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from playwright.async_api import expect

from app import metacognition as meta
from app.config import Endpoint
from app.metacognition import ASSESSMENT_INSTRUCTIONS
from app.policy import ROLE_INSTRUCTIONS
from app.runs import UsageError
from app.sandbox import SandboxResult
from app.timetravel import fork, list_checkpoints
from client.agent_client import AgentClient
from tests.conftest import Script, call, harness, make_settings, text
from tests.phase08.support import phase8_settings
from tests.phase13.support import api_routes, local, remote
from tests.ui.kit import ui

LIST = dict(path=".")
PLAN_WITH_ASSESSMENT = (
    "1. look at the files\n2. write the fix\n"
    "Confidence: 0.6\nAssumptions: the project uses pytest\nUnknowns: which module holds the parser"
)
REFUSAL = "I'm sorry, but I can't help with that."
MODEL_B = Endpoint(base_url="http://localhost:9/v1", model="model-b", api_key=None, context_window=100_000)
# The extras a run can add are off at every level (`metacognition.md` G7).
EXTRAS_OFF = {name: False for name in ("predict", "ledger", "confidence", "retrospective", "sources")}
ALL_OFF = {"assess": False, "monitor": False, "critic": False, "lessons": False} | EXTRAS_OFF


def nodes(events) -> list[str]:
    return [e.data["name"] for e in events if e.type == "node"]


def of(events, kind: str) -> list[dict[str, Any]]:
    return [e.data for e in events if e.type == kind]


def roles(script: Script) -> list[str]:
    return [role for role, _ in script.requests]


def system(messages: list[Any]) -> str:
    return str(messages[0].parts[0].content)


def at(tmp_path: Path, level: str, **kwargs: Any):
    return replace(make_settings(tmp_path, safety="sandboxed", **kwargs), metacognition=level)


def writes() -> Script:
    return Script(call("list_files", **LIST), call("write_file", path="a.txt", content="x\n"), text("done"))


class FailingTests:
    """Stands in for the container: the test command always fails the same way."""

    async def run(self, command, workspace, network=False, timeout=None, on_output=None):
        return SandboxResult(1, "FAILED test_calc.py::test_add - assert -1 == 3\n1 failed in 0.03s")


# --- the model ---------------------------------------------------------------


def test_each_level_gives_the_defaults_and_a_run_can_change_them():
    assert meta.LEVEL_FEATURES == ("assess", "monitor", "critic", "lessons")
    assert meta.FEATURES == (*meta.LEVEL_FEATURES, *EXTRAS_OFF)
    assert meta.defaults("off") == ALL_OFF
    assert meta.defaults("light") == {"assess": True, "monitor": True, "critic": False, "lessons": True} | EXTRAS_OFF
    assert meta.defaults("full") == {"assess": True, "monitor": True, "critic": True, "lessons": True} | EXTRAS_OFF
    for level in meta.MODES:
        assert meta.resolve(level) == meta.resolve(level, {}) == meta.defaults(level)
        assert meta.level_of(meta.defaults(level)) == level

    assert meta.resolve("light", {"critic": True}) == meta.defaults("full")
    assert meta.resolve("full", {"critic": False, "lessons": False}) == {
        "assess": True, "monitor": True, "critic": False, "lessons": False} | EXTRAS_OFF
    assert meta.level_of({"assess": True, "monitor": False, "critic": False, "lessons": True}) == "custom"
    # With `off` the graph has no Monitor: everything else can still be switched on.
    assert meta.resolve("off", {"assess": True, "critic": True, "lessons": True}) == {
        "assess": True, "monitor": False, "critic": True, "lessons": True} | EXTRAS_OFF
    assert meta.resolve("off", {"monitor": False}) == ALL_OFF

    with pytest.raises(ValueError, match="unknown feature 'loud'; choose from assess, monitor, critic, lessons, predict"):
        meta.resolve("light", {"loud": True})
    with pytest.raises(ValueError, match="critic must be true or false"):
        meta.resolve("light", {"critic": "yes"})
    with pytest.raises(ValueError, match="critic must be true or false"):
        meta.resolve("light", {"critic": 1})
    with pytest.raises(ValueError, match="expected an object"):
        meta.resolve("light", ["critic"])
    with pytest.raises(ValueError, match="start it with --metacognition light"):
        meta.resolve("off", {"monitor": True})

    listed = meta.feature_list("off")
    assert [f["id"] for f in listed] == list(meta.FEATURES)
    assert [f["id"] for f in listed if not f["available"]] == ["monitor", "confidence"]
    assert [f["id"] for f in listed if f["extra_calls"]] == ["critic", "retrospective"]
    assert [f["id"] for f in meta.feature_list("full") if f["default"]] == list(meta.LEVEL_FEATURES)
    assert all(f["label"] and f["description"] for f in listed)


# --- runs --------------------------------------------------------------------


async def test_a_run_that_asks_for_nothing_runs_as_the_level_says(tmp_path):
    async def run(sub: str, **kw: Any):
        script = writes()
        async with harness(at(tmp_path / sub, "light"), script) as h:
            values = await h.run(**kw)
            events = await h.events()
            stored = await h.runtime.threads.get("t1")
        return values, events, script, stored

    values, events, script, stored = await run("plain")
    assert values["status"] == "done" and stored.metacognition is None
    assert nodes(events) == ["RecallMemory", "Plan", "Execute", "Monitor", "TestAndVerify", "Reflect"]
    assert roles(script) == ["planner", "executor", "executor", "executor"]
    assert "metacognition" not in of(events, "run_start")[0]  # the event is as it always was

    # Asking for exactly the defaults changes nothing in the run; only the choice is on record.
    again, events2, script2, stored2 = await run("same", metacognition={"critic": False})
    assert again["status"] == "done" and nodes(events2) == nodes(events) and roles(script2) == roles(script)
    assert [system(m) for _, m in script2.requests] == [system(m) for _, m in script.requests]
    assert stored2.metacognition == meta.defaults("light")
    assert of(events2, "run_start")[0]["metacognition"] == meta.defaults("light")


async def test_assess_off_asks_for_no_self_assessment_and_reads_none(tmp_path):
    script = Script(text("all done\nConfidence: 0.9"), plans=[PLAN_WITH_ASSESSMENT])
    async with harness(at(tmp_path / "off", "light"), script) as h:
        values = await h.run(metacognition={"assess": False})
        events = await h.events()
    assert values["status"] == "done"
    for role, messages in script.requests:
        assert system(messages) == ROLE_INSTRUCTIONS[role] and ASSESSMENT_INSTRUCTIONS not in system(messages)
    assert values["plan_assessment"] is None and values["result_assessment"] is None
    assert values["plan"] == ["look at the files", "write the fix"]
    assert values["result"] == "all done\nConfidence: 0.9"  # plain text, untouched
    assert "Monitor" in nodes(events)  # the Monitor is a separate switch, and stayed on

    # The same script with the default: the lines are asked for and read.
    script = Script(text("all done\nConfidence: 0.9"), plans=[PLAN_WITH_ASSESSMENT])
    async with harness(at(tmp_path / "on", "light"), script) as h:
        values = await h.run()
    assert ASSESSMENT_INSTRUCTIONS in system(script.requests[0][1])
    assert values["plan_assessment"]["confidence"] == 0.6 and values["result_assessment"]["confidence"] == 0.9
    assert values["result"] == "all done"

    # On a server started with `off`, a run can switch self-assessment on for itself.
    script = Script(text("all done\nConfidence: 0.9"), plans=[PLAN_WITH_ASSESSMENT])
    async with harness(at(tmp_path / "up", "off"), script) as h:
        values = await h.run(metacognition={"assess": True})
        assert "Monitor" not in nodes(await h.events())
    assert values["plan_assessment"]["confidence"] == 0.6 and values["result"] == "all done"


async def test_monitor_off_lets_a_loop_run_to_the_limit_and_routes_a_refusal_inline(tmp_path):
    # Two runs on one server, with one graph: the Monitor watches one and not the other.
    script = Script(call("list_files", **LIST), repeat_last=True)
    async with harness(at(tmp_path / "loop", "light", max_steps=6), script) as h:
        assert "Monitor" in set(h.graph.get_graph().nodes)
        unwatched = await h.run("free", metacognition={"monitor": False})
        free_events = await h.events("free")
        watched = await h.run("kept")
        kept_events = await h.events("kept")
    assert unwatched["status"] == "max_steps" and unwatched["replans"] == 0
    assert "Monitor" not in nodes(free_events) and not of(free_events, "monitor")
    assert of(free_events, "run_start")[0]["metacognition"]["monitor"] is False
    assert watched["replans"] >= 1 and "replan" in [d["decision"] for d in of(kept_events, "monitor")]

    # An ordinary run still reaches its approval gate, tests and reflection without the Monitor.
    seen: list[str] = []

    async def approve(pending):
        seen.extend(c["tool"] for c in pending)
        return {c["tool_call_id"]: {"decision": "approve"} for c in pending}

    script = writes()
    async with harness(replace(make_settings(tmp_path / "gate", safety="safe"), metacognition="light"), script) as h:
        values = await h.run(approver=approve, metacognition={"monitor": False})
        assert nodes(await h.events()) == ["RecallMemory", "Plan", "Execute", "ApprovalGate", "Execute",
                                           "TestAndVerify", "Reflect"]
    assert values["status"] == "done" and seen == ["write_file"]

    # A refusal is rerouted by the node itself, as with --metacognition off.
    first = Script(text(REFUSAL))
    second = Script(call("write_file", path="a.txt", content="x\n"), text("wrote a.txt"))
    settings = replace(at(tmp_path / "refusal", "light"), ladder=(MODEL_B,))
    async with harness(settings, first, ladder_models=[second.model]) as h:
        values = await h.run(metacognition={"monitor": False})
        events = await h.events()
    assert values["status"] == "done" and values["result"] == "wrote a.txt" and values["reroutes"] == 1
    assert "Monitor" not in nodes(events) and len(of(events, "reroute")) == 1

    # With `off` there is no Monitor to switch on: the run is refused before anything is recorded.
    async with harness(at(tmp_path / "none", "off"), writes()) as h:
        with pytest.raises(UsageError, match="start it with --metacognition light"):
            await h.run(metacognition={"monitor": True})
        assert await h.runtime.threads.get("t1") is None
        with pytest.raises(UsageError, match="unknown feature 'loud'"):
            await h.run(metacognition={"loud": True})


async def test_critic_is_one_extra_call_before_a_risky_step_only_for_the_run_that_asked(tmp_path):
    script = writes()
    async with harness(at(tmp_path / "on", "light"), script) as h:
        values = await h.run(metacognition={"critic": True})
        events = await h.events()
        assert (await h.runtime.threads.get("t1")).metacognition == meta.defaults("full")
        assert (h.workspace() / "a.txt").is_file()
    assert values["status"] == "done"
    assert roles(script) == ["planner", "executor", "executor", "risk_critic", "executor"]
    (verdict,) = of(events, "critic")
    assert verdict["verdict"] == "proceed" and verdict["calls"][0]["tool"] == "write_file"
    assert values["step_count"] == 5  # the critic's call counts as a step

    # On a server started with `full`, a run can do without it.
    script = writes()
    async with harness(at(tmp_path / "off", "full"), script) as h:
        values = await h.run(metacognition={"critic": False})
        assert not of(await h.events(), "critic")
    assert roles(script) == ["planner", "executor", "executor", "executor"] and values["step_count"] == 4

    # A concern still makes the call wait for the human.
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done"))
    script.critics = ["VERDICT: concern\nREASON: the plan does not mention this file"]
    async with harness(at(tmp_path / "concern", "light"), script) as h:
        values = await h.run(metacognition={"critic": True})
        assert values["status"] == "awaiting_approval" and not (h.workspace() / "a.txt").exists()
        (request,) = of(await h.events(), "approval_request")
        assert request["reasons"] == ["critic"]


async def test_lessons_off_writes_no_lesson_after_a_failed_run(tmp_path):
    lesson = "When the tests still fail after a fix, read the assertion message before editing again."

    async def failed_run(sub: str, **kw: Any):
        settings = replace(phase8_settings(tmp_path / sub, safety="sandboxed", max_tool_retries=2),
                           test_command="run-the-tests")
        script = Script(text("nothing to change"), repeat_last=True)
        script.lessons = [f"LESSON: {lesson}"]
        async with harness(settings, script, sandbox=FailingTests()) as h:
            values = await h.run(task="make the tests pass", **kw)
            stored = await h.runtime.memory.items("local", "lessons")
            events = await h.events()
        return values, [item["text"] for item in stored], script, events

    values, stored, script, events = await failed_run("on")
    assert values["status"] == "tests_failed" and stored == [lesson] and roles(script)[-1] == "reflector"

    values, stored, script, events = await failed_run("off", metacognition={"lessons": False})
    assert values["status"] == "tests_failed" and stored == []
    assert "reflector" not in roles(script) and not of(events, "lesson")
    assert nodes(events)[-1] == "Reflect"  # the node is still there; it writes nothing


async def test_a_fork_keeps_its_parents_features_and_a_resume_keeps_its_own(tmp_path):
    seen: list[str] = []

    async def approve(pending):
        seen.extend(c["tool"] for c in pending)
        return {c["tool_call_id"]: {"decision": "approve"} for c in pending}

    script = Script(call("write_file", path="a.txt", content="x\n"), text("done"),
                    call("write_file", path="a.txt", content="x\n"), text("done again"))
    settings = replace(make_settings(tmp_path, safety="safe"), metacognition="light")
    async with harness(settings, script) as h:
        values = await h.run(metacognition={"critic": True, "monitor": False})
        assert values["status"] == "awaiting_approval"
        # The run is resumed by a fresh process: the choice comes back from the thread registry.
        h.runtime.thread_meta.clear()
        h.runtime.thread_safety.clear()
        values = await h.resume(approver=approve)
        assert values["status"] == "done" and "Monitor" not in nodes(await h.events())
        assert roles(script).count("risk_critic") == 1

        first = (await list_checkpoints(h.graph, "t1"))[0]
        made = await fork(h.runtime, h.graph, "t1", first["checkpoint_id"], "f1")
        child = await h.runtime.threads.get(made["thread_id"])
        assert child.metacognition == {"assess": True, "monitor": False, "critic": True, "lessons": True} | EXTRAS_OFF
        assert h.runtime.meta_for("f1") == child.metacognition


# --- the API -----------------------------------------------------------------


async def test_the_api_lists_the_features_and_a_run_is_started_with_its_own(tmp_path):
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done"),
                    call("write_file", path="b.txt", content="y\n"), text("done"))
    async with local(tmp_path, script, safety="sandboxed") as (box, me):
        assert ("GET", "/api/v1/metacognition") in api_routes(box.served.app)
        listed = (await me.get("/metacognition")).json()
        assert listed["level"] == "light" and listed["features"] == meta.feature_list("light")
        assert (await me.get("/options")).json()["metacognition_features"] == listed["features"]
        schema = (await me.get("/openapi.json")).json()
        assert "get" in schema["paths"]["/api/v1/metacognition"]

        # What is wrong with a request is named, and nothing is started.
        for body, why in (({"loud": True}, "unknown feature 'loud'"), ({"critic": "yes"}, "must be true or false"),
                          ("critic", "expected an object")):
            refused = await me.post("/threads", {"task": "write a file", "safety": "sandboxed", "metacognition": body})
            assert refused.status_code == 400 and why in refused.json()["error"], refused.text
        assert (await me.get("/threads")).json()["threads"] == []

        plain = (await me.post("/threads", {"task": "write a file", "safety": "sandboxed"})).json()["thread_id"]
        seen = await box.wait(me, plain, "done")
        assert seen["metacognition"] == "light" and seen["metacognition_features"] == meta.defaults("light")

        chosen = (await me.post("/threads", {"task": "write a file", "safety": "sandboxed",
                                             "metacognition": {"critic": True, "lessons": False}})).json()["thread_id"]
        seen = await box.wait(me, chosen, "done")
        assert seen["metacognition"] == "custom"
        assert seen["metacognition_features"] == {"assess": True, "monitor": True, "critic": True,
                                                  "lessons": False} | EXTRAS_OFF
        events = (await me.get(f"/threads/{chosen}/events")).json()["events"]
        assert [e["data"]["verdict"] for e in events if e["type"] == "critic"] == ["proceed"]
        assert not [e for e in (await me.get(f"/threads/{plain}/events")).json()["events"] if e["type"] == "critic"]


async def test_a_server_started_with_off_says_the_monitor_is_unavailable(tmp_path):
    off = at(tmp_path, "off")
    from tests.ui.kit import serving
    from tests.phase13.support import Remote

    async with harness(off, writes()) as h:
        async with serving(h) as (served, port):
            box = Remote(h, served, port)
            me = box.caller()
            try:
                assert (await me.http.get(served.security.start_url().replace(box.base, ""))).status_code == 303
                me.csrf = (await me.get("/session")).json()["csrf"]
                listed = (await me.get("/metacognition")).json()
                assert listed["level"] == "off"
                assert {f["id"]: f["available"] for f in listed["features"]} == {
                    "assess": True, "monitor": False, "critic": True, "lessons": True,
                    # Acting on confidence is the Monitor's work, so it goes with it.
                    "predict": True, "ledger": True, "confidence": False, "retrospective": True, "sources": True}
                refused = await me.post("/threads", {"task": "write a file", "safety": "sandboxed",
                                                     "metacognition": {"monitor": True}})
                assert refused.status_code == 400 and "--metacognition light" in refused.json()["error"]
                started = await me.post("/threads", {"task": "write a file", "safety": "sandboxed",
                                                     "metacognition": {"critic": True}})
                seen = await box.wait(me, started.json()["thread_id"], "done")
                assert seen["metacognition_features"] == {"assess": False, "monitor": False, "critic": True,
                                                          "lessons": False} | EXTRAS_OFF
            finally:
                await box.close()


async def test_a_read_key_can_list_the_features_and_the_client_passes_them(tmp_path):
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done"))
    async with remote(tmp_path, script, safety="sandboxed") as r:
        alice = await r.signed_in("alice")
        reader = r.caller((await alice.make_key("read"))["value"])
        assert (await reader.get("/metacognition")).json()["level"] == "light"
        assert (await r.caller().http.get("/api/v1/metacognition")).status_code == 401
        refused = await reader.post("/threads", {"task": "x", "metacognition": {"critic": True}})
        assert refused.json()["guard"] == "scope"

        key = (await alice.make_key("run"))["value"]
        async with AgentClient(r.base, key) as agent:
            assert [f["id"] for f in (await agent.metacognition())["features"]] == list(meta.FEATURES)
            thread_id = await agent.start_run("write a file", safety="sandboxed", metacognition={"critic": True})
            seen = await r.wait(alice, thread_id, "done")
        assert seen["metacognition"] == "full" and seen["metacognition_features"]["critic"] is True


# --- the UI ------------------------------------------------------------------


async def test_ui_new_run_has_a_switch_per_feature_and_the_run_shows_what_it_used(tmp_path):
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done"))
    async with ui(tmp_path, script) as view:
        page = view.page
        await page.goto(f"{view.base}/new")
        await expect(page.get_by_test_id("metacognition-level")).to_have_text("light")
        await expect(page.get_by_test_id("meta-feature")).to_have_count(9)
        # The switches start where the level puts them.
        for name, on in meta.defaults("light").items():
            await expect(page.get_by_test_id(f"meta-{name}")).to_have_attribute("aria-checked", str(on).lower())
        critic = page.locator('[data-testid="meta-feature"][data-value="critic"]')
        await expect(critic).to_contain_text("One extra model call before each risky step")
        await expect(page.get_by_test_id("meta-unavailable")).to_have_count(0)

        await page.get_by_test_id("meta-critic").click()
        await page.get_by_test_id("meta-lessons").click()
        await expect(page.get_by_test_id("meta-critic")).to_have_attribute("aria-checked", "true")
        await expect(page.get_by_test_id("meta-lessons")).to_have_attribute("aria-checked", "false")
        await page.get_by_test_id("task-input").fill("write a file")
        await view.shot("extras", "new-run-metacognition")
        await page.get_by_test_id("start-run").click()
        await page.wait_for_url("**/threads/*")
        thread_id = page.url.rsplit("/", 1)[-1].split("?")[0]
        # The form starts in the safe tier: the write waits, with the critic's verdict beside it.
        await view.wait_status(thread_id, "awaiting_approval")
        await page.get_by_test_id("approve").click()
        await view.wait_status(thread_id, "done")

        stored = await view.h.runtime.threads.get(thread_id)
        assert stored.metacognition == {"assess": True, "monitor": True, "critic": True, "lessons": False} | EXTRAS_OFF
        assert "risk_critic" in roles(script)
        await view.open_thread(thread_id)
        await expect(page.get_by_test_id("run-metacognition")).to_have_text("custom")
        await expect(page.get_by_test_id("run-meta-critic")).to_have_text("critic on")
        await expect(page.get_by_test_id("run-meta-lessons")).to_have_text("lessons off")
        await expect(page.get_by_test_id("run-meta-monitor")).to_have_text("monitor on")
        await expect(page.get_by_test_id("guard-replans")).to_be_visible()
        await view.shot("extras", "run-metacognition-features")

    # A run that switched the Monitor off shows no replan counter.
    async with ui(tmp_path / "free", Script(text("done"))) as view:
        page = view.page
        result = await view.post("/api/threads", {"task": "say done", "safety": "sandboxed",
                                                  "metacognition": {"monitor": False}})
        thread_id = result["body"]["thread_id"]
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        await expect(page.get_by_test_id("run-meta-monitor")).to_have_text("monitor off")
        await expect(page.get_by_test_id("guard-replans")).to_have_count(0)
        await expect(page.get_by_test_id("run-replans")).to_have_count(0)


async def test_ui_on_a_server_started_with_off_the_monitor_switch_is_disabled(tmp_path):
    script = Script(text("done\nConfidence: 0.8"))
    async with ui(tmp_path, script, settings=at(tmp_path, "off")) as view:
        page = view.page
        await page.goto(f"{view.base}/new")
        await expect(page.get_by_test_id("metacognition-level")).to_have_text("off")
        for name in meta.FEATURES:
            await expect(page.get_by_test_id(f"meta-{name}")).to_have_attribute("aria-checked", "false")
        await expect(page.get_by_test_id("meta-monitor")).to_have_attribute("aria-disabled", "true")
        # The Monitor, and acting on confidence, which is the Monitor's work.
        await expect(page.get_by_test_id("meta-confidence")).to_have_attribute("aria-disabled", "true")
        await expect(page.get_by_test_id("meta-unavailable")).to_have_count(2)
        await expect(page.get_by_test_id("meta-unavailable").first).to_contain_text("--metacognition off")
        await view.shot("extras", "new-run-metacognition-off")

        # The others work: self-assessment switched on for this run alone.
        await page.get_by_test_id("meta-assess").click()
        await page.get_by_test_id("task-input").fill("say done")
        await page.get_by_test_id("start-run").click()
        await page.wait_for_url("**/threads/*")
        thread_id = page.url.rsplit("/", 1)[-1].split("?")[0]
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        await expect(page.get_by_test_id("run-meta-assess")).to_have_text("assess on")
        await expect(page.get_by_test_id("run-meta-monitor")).to_have_text("monitor off")
        await expect(page.get_by_test_id("guard-replans")).to_have_count(0)
