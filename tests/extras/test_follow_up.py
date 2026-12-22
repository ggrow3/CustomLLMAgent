"""Follow-ups: a new prompt on a thread that has ended runs in the same thread, with the files,
conversation, tier and switches it has, and limits that count from the new prompt."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from playwright.async_api import expect
from pydantic_ai.messages import SystemPromptPart, UserPromptPart

from app import metacognition as meta
from app.runs import UsageError
from app.state import TURN_COUNTERS, follow_up_state
from client.agent_client import AgentClient, ApiError
from tests.conftest import Script, call, harness, make_settings, text
from tests.phase07.support import (
    CLAIM_MOON,
    CLAIM_TIDES,
    MOON,
    Q_MOON,
    Q_TIDES,
    TIDES,
    FakeWeb,
    ResearchScript,
    fetch_then,
    findings,
    make_web,
    research_settings,
    said,
)
from tests.phase08.support import ACCEPT, DRAFT_1, WritingScript, phase8_settings, user_prompts
from tests.phase13.support import local, remote
from tests.ui.kit import ui

SURE = "\nConfidence: 0.9\nAssumptions: none\nUnknowns: none"
FIRST = "write add() in calc.py"
SECOND = "now add multiply() to the same file"


def two_turns() -> Script:
    return Script(
        call("write_file", path="calc.py", content="def add(a, b):\n    return a + b\n"), text("add is written" + SURE),
        call("write_file", path="calc.py",
             content="def add(a, b):\n    return a + b\n\n\ndef multiply(a, b):\n    return a * b\n"),
        text("multiply is added" + SURE),
    )


def user_texts(messages: list[Any]) -> list[str]:
    return [str(part.content) for message in messages for part in getattr(message, "parts", [])
            if isinstance(part, UserPromptPart)]


def system_text(messages: list[Any]) -> str:
    return "".join(str(part.content) for part in messages[0].parts if isinstance(part, SystemPromptPart))


def of(events, kind: str) -> list[dict[str, Any]]:
    return [e.data for e in events if e.type == kind]


def test_follow_up_state_starts_the_turn_again_and_keeps_the_rest():
    values = {"task": FIRST, "status": "done", "result": "ok", "step_count": 4, "replans": 1, "tool_retries": 2,
              "epoch": 3, "research_round": 2, "plan": ["a"], "ledger": [{"id": "A1"}], "turns": []}
    made = follow_up_state(values, SECOND, "sha1")
    assert made["task"] == SECOND and made["status"] == "running" and made["plan"] == [] and made["result"] == ""
    assert made["turn"] == 2 and made["epoch"] == 4 and made["snapshot_sha"] == "sha1" and made["round_base"] == 2
    assert made["turns"] == [{"turn": 1, "task": FIRST, "status": "done", "result": "ok", "steps": 4}]
    # Counters have reducers that add: each is given back, so the sum is zero.
    assert made["step_count"] == -4 and made["replans"] == -1 and made["tool_retries"] == -2
    assert all(made[name] == -(values.get(name) or 0) for name in TURN_COUNTERS)
    assert "cost" not in made and "histories" not in made and "tainted_by_untrusted" not in made
    assert made["ledger"] is None and made["plan_assessment"] is None and made["retrospective"] is None
    again = follow_up_state({**values, **made, "step_count": 2, "status": "max_steps"}, "third", None)
    assert again["turn"] == 3 and [t["turn"] for t in again["turns"]] == [1, 2]
    assert again["turns"][1]["task"] == SECOND and again["turns"][1]["status"] == "max_steps"
    # A plan's confidence is acted on once per plan: a follow-up's plan is a new one.
    assert meta.confidence_key("planner", {"replans": 0}) == "planner:0"
    assert meta.confidence_key("planner", {"replans": 0, "turn": 2}) == "planner:0:turn2"


async def test_a_follow_up_runs_in_the_same_thread_with_its_conversation_and_files(tmp_path):
    script = two_turns()
    async with harness(make_settings(tmp_path, safety="sandboxed"), script) as h:
        first = await h.run(task=FIRST)
        assert first["status"] == "done" and first["turn"] == 1 and first["turns"] == []
        before = len(script.requests)
        steps_first = first["step_count"]
        second = await h.run(task=SECOND, follow_up=True)
        events = await h.events()
        assert (h.workspace() / "calc.py").read_text(encoding="utf-8").count("def ") == 2

    assert second["status"] == "done" and second["task"] == SECOND and second["result"] == "multiply is added"
    assert second["turn"] == 2 and second["turns"] == [
        {"turn": 1, "task": FIRST, "status": "done", "result": "add is written", "steps": steps_first}]
    # The step limit counts from the new prompt; the cost counts the whole thread.
    assert second["step_count"] == steps_first and second["replans"] == 0
    assert second["cost"]["tokens_in"] > first["cost"]["tokens_in"]

    later = script.requests[before:]
    planner = next(messages for role, messages in later if role == "planner")
    executor = next(messages for role, messages in later if role == "executor")
    first_planner = next(messages for role, messages in script.requests if role == "planner")
    first_executor = next(messages for role, messages in script.requests if role == "executor")
    # Index 0 is what it was: the new prompt is a message of its own, after the conversation.
    assert system_text(planner) == system_text(first_planner) and system_text(executor) == system_text(first_executor)
    said = user_texts(planner)
    assert said[0] == FIRST and said[-1].startswith("[follow-up request]") and SECOND in said[-1]
    assert f"1. {FIRST} (ended: done)" in said[-1]
    told = user_texts(executor)
    assert FIRST in told[0] and told[-1].startswith("[context: a follow-up request]") and SECOND in told[-1]
    assert len(executor) > len(first_executor)  # it has its earlier calls and results

    turns = of(events, "turn")
    assert turns == [{"turn": 2, "task": SECOND}]
    kinds = [e.type for e in events]
    assert kinds.count("run_start") == 2 and kinds.count("run_end") == 2
    assert kinds.index("turn") > kinds.index("run_end")
    # Every node of the second prompt reported again.
    names = [e.data["name"] for e in events if e.type == "node"]
    cut = next(i for i, e in enumerate(e for e in events if e.type in ("node", "turn")) if e.type == "turn")
    assert names[:cut] == names[cut:] and names[cut:][:3] == ["RecallMemory", "Plan", "Execute"]


async def test_the_step_limit_is_per_prompt(tmp_path):
    script = two_turns()
    async with harness(make_settings(tmp_path, safety="sandboxed", max_steps=4), script) as h:
        first = await h.run(task=FIRST)
        assert first["status"] == "done" and 2 < first["step_count"] <= 4
        # One prompt alone fits the limit; two would not if the count went on.
        second = await h.run(task=SECOND, follow_up=True)
    assert second["status"] == "done" and second["step_count"] == first["step_count"]


async def test_a_follow_up_is_refused_when_there_is_nothing_ended_to_follow(tmp_path):
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done" + SURE))
    async with harness(make_settings(tmp_path, safety="safe"), script) as h:
        with pytest.raises(UsageError, match="no thread 't1' to follow up"):
            await h.run(task=SECOND, follow_up=True)
        parked = await h.run(task=FIRST)  # waits for a yes to the write
        assert parked["status"] == "awaiting_approval"
        with pytest.raises(UsageError, match="has not ended .*a follow-up is sent after the run has ended"):
            await h.run(task=SECOND, follow_up=True)
        with pytest.raises(UsageError, match="--follow-up sends a new prompt"):
            await h.run(task=SECOND, follow_up=True, resume=True)
        assert not of(await h.events(), "turn")
    async with harness(make_settings(tmp_path / "b", safety="sandboxed"), Script(text("done" + SURE))) as h:
        await h.run(task=FIRST)
        with pytest.raises(UsageError, match="a follow-up needs a prompt"):
            await h.run(task="  ", follow_up=True)


async def ended(caller, thread_id: str, turn: int) -> dict[str, Any]:
    """The thread's detail once prompt `turn` has ended."""
    seen: dict[str, Any] = {}
    for _ in range(600):
        seen = (await caller.get(f"/threads/{thread_id}")).json()
        if seen.get("turn") == turn and seen.get("status") == "done" and seen.get("can_follow_up"):
            return seen
        await asyncio.sleep(0.05)
    raise AssertionError(f"thread {thread_id}: turn {seen.get('turn')}, status {seen.get('status')!r}")


async def test_api_follow_up_keeps_the_runs_choices_and_checks_who_asks(tmp_path):
    script = two_turns()
    async with local(tmp_path, script, safety="sandboxed") as (box, me):
        started = await me.post("/threads", {"task": FIRST, "safety": "sandboxed",
                                             "metacognition": {"sources": True, "lessons": False}})
        thread_id = started.json()["thread_id"]
        assert (await me.post("/threads/nope/follow-up", {"task": SECOND})).status_code == 404
        detail = await ended(me, thread_id, 1)
        assert detail["task"] == detail["first_task"] == FIRST
        assert detail["turns"] == [{"turn": 1, "task": FIRST, "status": "done", "current": True}]

        empty = await me.post(f"/threads/{thread_id}/follow-up", {"task": " "})
        assert empty.status_code == 400 and empty.json()["error"] == "a prompt is required"
        sent = await me.post(f"/threads/{thread_id}/follow-up", {"task": SECOND})
        assert sent.status_code == 200 and sent.json() == {"ok": True, "thread_id": thread_id}
        detail = await ended(me, thread_id, 2)
        assert detail["task"] == SECOND and detail["first_task"] == FIRST
        assert [(t["turn"], t["task"], t["status"]) for t in detail["turns"]] == [
            (1, FIRST, "done"), (2, SECOND, "done")]
        assert detail["turns"][0]["result"] == "add is written" and "current" not in detail["turns"][0]
        assert detail["turns"][1]["current"] is True
        # The switches and the tier are the ones the thread started with.
        assert detail["safety"] == "sandboxed"
        assert detail["metacognition_features"]["sources"] is True
        assert detail["metacognition_features"]["lessons"] is False
        used = (await me.get(f"/threads/{thread_id}/files-used")).json()
        assert used["enabled"] is True and used["files"][0]["path"] == "calc.py" and used["files"][0]["writes"] == 2
        listed = (await me.get("/threads")).json()["threads"]
        assert [(t["thread_id"], t["task"]) for t in listed] == [(thread_id, FIRST)]  # one thread, not two


async def test_remote_follow_up_needs_the_run_scope_and_the_owner(tmp_path):
    script = two_turns()
    async with remote(tmp_path, script, safety="sandboxed") as r:
        alice, bob = await r.signed_in("alice"), await r.signed_in("bob")
        thread_id = (await alice.post("/threads", {"task": FIRST, "safety": "sandboxed"})).json()["thread_id"]
        await ended(alice, thread_id, 1)
        assert (await bob.post(f"/threads/{thread_id}/follow-up", {"task": SECOND})).status_code == 404
        reader = r.caller((await alice.make_key("read", name="reads"))["value"])
        refused = await reader.post(f"/threads/{thread_id}/follow-up", {"task": SECOND})
        assert refused.status_code == 403 and refused.json()["scope"] == "run"
        key = (await alice.make_key("run", "read", name="runs"))["value"]
        async with AgentClient(r.base, key) as agent:
            with pytest.raises(ApiError) as missing:
                await agent.follow_up("nope", SECOND)
            assert missing.value.status == 404
            await agent.follow_up(thread_id, SECOND)
        assert (await ended(alice, thread_id, 2))["task"] == SECOND


async def test_ui_follow_up_box_continues_the_run_and_shows_each_prompt(tmp_path):
    async with ui(tmp_path, two_turns()) as view:
        page = view.page
        thread_id = await view.start_run(FIRST)
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        box = page.get_by_test_id("follow-up")
        await expect(box).to_be_visible()
        send = page.get_by_test_id("follow-up-send")
        await expect(send).to_be_disabled()  # nothing typed yet
        await expect(page.get_by_test_id("turn-divider")).to_have_count(0)
        await page.get_by_test_id("follow-up-input").fill(SECOND)
        await view.shot("extras", "follow-up-box")
        await send.click()
        await view.wait_status(thread_id, "done")
        await expect(page.get_by_test_id("thread-task")).to_have_text(SECOND)
        await expect(page.get_by_test_id("thread-turn")).to_contain_text("prompt 2 of 2")
        await expect(page.get_by_test_id("thread-first-task")).to_contain_text(FIRST)
        divider = page.get_by_test_id("turn-divider")
        await expect(divider).to_have_count(1)
        await expect(divider).to_contain_text("Follow-up 2")
        await expect(divider).to_contain_text(SECOND)
        await expect(page.get_by_test_id("follow-up-input")).to_have_value("")
        await expect(box).to_be_visible()  # it has ended again: another can be sent
        await divider.evaluate("e => e.scrollIntoView({block: 'start'})")
        await view.shot("extras", "follow-up-timeline")

        # The graph traces the prompt that is current; the earlier one can be chosen.
        await page.get_by_test_id("tab-graph").click()
        steps = page.get_by_test_id("trace-step")
        names = page.get_by_test_id("trace-name")
        events = await view.h.events(thread_id)
        cut = next(e.id for e in events if e.type == "turn")
        first = [e.data["name"] for e in events if e.type == "node" and e.id < cut]
        second = [e.data["name"] for e in events if e.type == "node" and e.id > cut]
        await expect(names).to_have_text(second)
        picker = page.get_by_test_id("trace-turn")
        await expect(picker).to_have_value("2")
        await picker.select_option("1")
        await expect(names).to_have_text(first)
        await expect(page.locator('[data-testid="graph-node"].active')).to_have_count(0)
        await view.shot("extras", "follow-up-graph")
        # The Result tab shows what the whole thread changed.
        await page.get_by_test_id("tab-result").click()
        await expect(page.get_by_test_id("result-turns")).to_contain_text(FIRST)
        await expect(page.get_by_test_id("result-turns")).to_contain_text("add is written")


async def test_ui_no_follow_up_box_while_a_run_waits(tmp_path):
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done" + SURE))
    async with ui(tmp_path, script, safety="safe") as view:
        page = view.page
        thread_id = await view.start_run(FIRST, safety="safe")
        await view.wait_status(thread_id, "awaiting_approval")
        await view.open_thread(thread_id)
        await expect(page.get_by_test_id("approval-panel")).to_be_visible()
        await expect(page.get_by_test_id("follow-up")).to_have_count(0)
        refused = await view.post(f"/api/threads/{thread_id}/follow-up", {"task": SECOND})
        assert refused["status"] == 409 and "a follow-up is sent after" in refused["body"]["error"]


async def test_a_research_follow_up_keeps_the_claims_and_goes_on_from_the_earlier_rounds(tmp_path):
    asked, then = "What causes the tides?", "And how long does the Moon take to go round?"
    script = ResearchScript([Q_TIDES], {
        Q_TIDES: fetch_then(TIDES, findings(CLAIM_TIDES)),
        Q_MOON: fetch_then(MOON, findings(CLAIM_MOON), query="moon orbit"),
    })
    async with harness(research_settings(tmp_path), script, web=make_web(FakeWeb())) as h:
        first = await h.run(task=asked, mode="research")
        assert first["status"] == "done" and list(first["branches"]) == ["r1-b1"]
        before = len(script.requests)
        script.questions = [Q_MOON]
        second = await h.run(task=then, follow_up=True)
        events = await h.events()
    assert second["status"] == "done" and second["turn"] == 2 and second["task"] == then
    # The new branch has an id of its own; the earlier branch and what it found are still there.
    assert sorted(second["branches"]) == ["r1-b1", "r2-b1"]
    assert second["round_base"] == 1 and second["research_round"] == 2
    assert {c["text"] for c in second["claims"] if c["verified"]} == {CLAIM_TIDES[0], CLAIM_MOON[0]}
    assert {TIDES, MOON} <= {s["url"] for s in second["sources"].values()}
    assert of(events, "turn") == [{"turn": 2, "task": then, "first_round": 2}]
    later = script.requests[before:]
    planner = said(next(messages for role, messages in later if role == "planner"))
    assert f"Earlier questions on this thread:\n- {asked}" in planner and f"Follow-up question:\n{then}" in planner
    synthesis = said(next(messages for role, messages in later if role == "synthesiser"))
    assert CLAIM_TIDES[0] in synthesis and CLAIM_MOON[0] in synthesis and then in synthesis and asked in synthesis
    # Only the new question was researched again.
    assert [role for role, _ in later].count("planner") == 1
    assert all("Your sub-question:\n" + Q_MOON in said(m) for role, m in later if role == "researcher")


async def test_a_writing_follow_up_is_a_revision_note(tmp_path):
    piece, note = "Write a short piece on the tides.", "Add one sentence on neap tides at the end."

    def revise(messages):
        assert f"The user's note for this revision:\n{note}" in user_prompts(messages)[-1]
        return text(DRAFT_1.strip() + "\n\nNeap tides, a week later, are the weakest.\n")

    script = WritingScript(drafts=[DRAFT_1, revise], critiques=[ACCEPT])
    async with harness(phase8_settings(tmp_path, safety="sandboxed"), script) as h:
        first = await h.run(task=piece, mode="writing")
        assert first["status"] == "done" and len(first["drafts"]) == 1
        second = await h.run(task=note, follow_up=True)
        events = await h.events()
        with pytest.raises(UsageError, match="a follow-up needs a prompt"):
            await h.run(task="", follow_up=True)
    # One way to go on with a piece: the prompt is the note of the next revision.
    assert second["status"] == "done" and second["task"] == piece
    assert [(d["version"], d["author"], d["reason"]) for d in second["drafts"]] == [
        (1, "writer", "first draft"), (2, "writer", "user note")]
    assert second["drafts"][1]["note"] == note
    assert not of(events, "turn") and not second.get("tainted_by_untrusted")
