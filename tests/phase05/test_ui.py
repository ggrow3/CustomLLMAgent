"""Metacognition in the UI: self-assessment, monitor decisions, the replan counter, questions."""

from __future__ import annotations

from dataclasses import replace

from playwright.async_api import expect

from tests.conftest import Script, call, make_settings, text, work_requests
from tests.ui.kit import SHOTS, ui

EVENT = '[data-testid="event"]'
FIRST_PLAN = (
    "1. look at the files\n2. write the fix\n"
    "Confidence: 0.7\nAssumptions: the project uses pytest\nUnknowns: which module holds the parser"
)
SECOND_PLAN = (
    "1. write the fix directly\n"
    "Confidence: 0.4\nAssumptions: the parser is in parser.py; no other caller depends on it\n"
    "Unknowns: whether the parser is the cause"
)
ANSWER = "Stop listing files. The fix is already written: report and finish."


def stuck_script() -> Script:
    """Loops, is replanned, proposes a write, loops again, and finishes once it is told to."""
    return Script(
        *[call("list_files", path=".")] * 3,
        call("write_file", path="parser.py", content="def parse(text):\n    return text.split()\n"),
        *[call("list_files", path=".")] * 3,
        text("Wrote parser.py and stopped listing files.\nConfidence: 0.9\nAssumptions: none\nUnknowns: none"),
        plans=[FIRST_PLAN, SECOND_PLAN],
    )


async def to_replan(view) -> str:
    """Up to the pause at the approval gate, after one replan."""
    thread_id = await view.start_run("Fix the parser", safety="safe")
    await view.wait_status(thread_id, "awaiting_approval")
    await view.open_thread(thread_id)
    await expect(view.page.get_by_test_id("pending-tool")).to_have_text("write_file")
    return thread_id


async def to_question(view, thread_id: str) -> None:
    """Approve the write; the run loops again and the Monitor asks."""
    await view.page.get_by_test_id("approve").click()
    await expect(view.page.get_by_test_id("question-text")).to_be_visible()
    await view.wait_status(thread_id, "awaiting_approval")


async def test_p05_d08_ui_shows_self_assessment_monitor_decisions_replan_counter_and_questions(tmp_path):
    script = stuck_script()
    async with ui(tmp_path, script, limits={"max_replans": 1}) as view:
        page = view.page
        thread_id = await to_replan(view)

        # The plan's self-assessment, in the approval panel (the revised plan's, not the first one's).
        panel = page.get_by_test_id("approval-panel")
        await expect(panel.get_by_test_id("plan-confidence")).to_have_text("0.40")
        await expect(panel.get_by_test_id("plan-assumptions")).to_contain_text(
            "the parser is in parser.py; no other caller depends on it")
        await expect(panel.get_by_test_id("plan-unknowns")).to_contain_text("whether the parser is the cause")
        await expect(panel.get_by_test_id("plan-assessment")).to_contain_text("reported by the model")

        # The replan counter against its limit, in the guard bar and the inspector.
        await expect(page.get_by_test_id("guard-replans")).to_contain_text("1 of 1")
        await expect(page.get_by_test_id("run-replans")).to_have_text("1 of 1")
        await expect(page.get_by_test_id("run-metacognition")).to_have_text("light")
        await expect(page.locator('[data-testid="assessment"][data-of="plan"]')
                     .get_by_test_id("assessment-confidence")).to_have_text("0.40")

        # Monitor decisions are timeline events.
        monitors = page.locator(f'{EVENT}[data-type="monitor"]')
        await expect(monitors).to_have_count(2)
        await expect(monitors.nth(0)).to_contain_text("Monitor: replan")
        await expect(monitors.nth(0)).to_contain_text("the same tool call was made 3 times in a row")
        await expect(monitors.nth(0)).to_contain_text("replans 1 of 1")
        await expect(monitors.nth(1)).to_contain_text("Monitor: continue")
        events = await view.h.events(thread_id)
        assert [e.data["decision"] for e in events if e.type == "monitor"] == ["replan", "continue"]

        # Selecting a decision shows the signals: which fired, and every value.
        await monitors.nth(0).click()
        await expect(page.get_by_test_id("monitor-decision")).to_have_text("replan")
        await expect(page.get_by_test_id("monitor-replans")).to_have_text("1 of 1")
        signals = page.get_by_test_id("signal")
        names = await signals.evaluate_all("els => els.map(e => [e.dataset.name, e.dataset.fired])")
        assert names == [["repeated_tool_call", "true"], ["no_progress", "false"], ["tool_retry_rate", "false"],
                         ["planner_confidence", "false"], ["executor_confidence", "false"]]
        repeated = page.locator('[data-testid="signal"][data-name="repeated_tool_call"]')
        await expect(repeated).to_contain_text("fired")
        await expect(repeated.get_by_test_id("signal-value")).to_contain_text("value 3")
        await expect(repeated.get_by_test_id("signal-value")).to_contain_text("fires at 3")
        await expect(repeated).to_contain_text("list_files")
        await expect(page.locator('[data-testid="signal"][data-name="planner_confidence"]')
                     .get_by_test_id("signal-value")).to_contain_text("value 0.7")
        await monitors.nth(1).click()
        await expect(page.get_by_test_id("monitor-decision")).to_have_text("continue")
        await expect(page.locator('[data-testid="signal"][data-fired="true"]')).to_have_count(0)

        # The second loop reaches the limit: the Monitor's question, in the same panel as approvals.
        assert await page.get_by_test_id("inbox-count").inner_text() == "1"  # the approval
        await to_question(view, thread_id)
        question = page.locator('[data-testid="pending-call"][data-kind="question"]')
        await expect(question).to_have_count(1)
        await expect(question.get_by_test_id("question-text")).to_contain_text("The run is stuck")
        await expect(question.get_by_test_id("question-text")).to_contain_text("already replanned 1 time(s)")
        await expect(question.get_by_test_id("question-unknowns")).to_contain_text("whether the parser is the cause")
        await expect(question.get_by_test_id("answer-send")).to_be_disabled()  # nothing typed yet
        await expect(page.get_by_test_id("run-status")).to_have_text("waiting on you")
        await expect(page.locator(f'{EVENT}[data-type="ask_human"]')).to_contain_text("Question for you")
        await expect(page.locator(f'{EVENT}[data-type="monitor"]').last).to_contain_text("Monitor: ask human")

        # It is listed in the Inbox, and can be answered there.
        await expect(page.get_by_test_id("inbox-count")).to_have_text("1")
        await page.get_by_test_id("nav-inbox").click()
        item = page.locator(f'[data-testid="inbox-item"][data-thread="{thread_id}"]')
        await expect(item).to_have_count(1)
        await expect(item).to_contain_text("Question")
        await expect(item.get_by_test_id("inbox-question")).to_contain_text("The run is stuck")
        await expect(item.get_by_test_id("inbox-reason")).to_contain_text("needs your answer")
        await expect(item.get_by_test_id("inbox-approve")).to_have_count(0)  # a question is not approved
        await expect(page).to_have_title("(1) Agent")
        await item.locator('textarea[data-testid="inbox-answer-text"]').fill(ANSWER)
        await item.get_by_test_id("inbox-answer-send").click()
        values = await view.wait_status(thread_id, "done")
        await expect(page.get_by_test_id("inbox-empty")).to_be_visible()
        assert values["result"] == "Wrote parser.py and stopped listing files."
        sent = [str(p.content) for p in work_requests(script)[-1][1][-1].parts if p.part_kind == "user-prompt"]
        assert len(sent) == 1 and ANSWER in sent[0]

        # Afterwards: the answer is in the timeline, and the result carries its own self-assessment.
        await view.open_thread(thread_id)
        await expect(page.locator(f'{EVENT}[data-type="human_answer"]')).to_contain_text(f"Your answer: {ANSWER}")
        await expect(page.locator('[data-testid="assessment"][data-of="result"]')
                     .get_by_test_id("assessment-confidence")).to_have_text("0.90")
        await expect(page.get_by_test_id("guard-replans")).to_contain_text("1 of 1")
        await expect(page.get_by_test_id("approval-panel")).to_have_count(0)

    # With --metacognition off the UI shows none of it, and the drawing has no Monitor.
    off = replace(make_settings(tmp_path / "off", safety="sandboxed"), metacognition="off")
    async with ui(tmp_path / "off", Script(call("write_file", path="a.txt", content="x\n"), text("done")),
                  settings=off) as view:
        page = view.page
        thread_id = await view.start_run("write a file")
        await view.wait_status(thread_id, "done")
        await page.goto(f"{view.base}/threads/{thread_id}?tab=graph")
        graph = page.get_by_test_id("graph-svg")
        await expect(graph.locator('g.node[data-node="Execute"]')).to_be_visible()
        await expect(graph.locator('g.node[data-node="Monitor"]')).to_have_count(0)
        await expect(page.get_by_test_id("guard-replans")).to_have_count(0)
        await expect(page.get_by_test_id("run-replans")).to_have_count(0)
        await expect(page.get_by_test_id("assessment")).to_have_count(0)
        await page.goto(f"{view.base}/new")
        await expect(page.get_by_test_id("metacognition-level")).to_have_text("off")


async def test_p05_d09_screenshots_of_a_replan_and_an_ask_human_question_are_saved(tmp_path):
    folder = SHOTS / "phase05"
    names = ("replan", "ask-human")
    for name in names:
        (folder / f"{name}.png").unlink(missing_ok=True)

    async with ui(tmp_path, stuck_script(), limits={"max_replans": 1}) as view:
        page = view.page
        thread_id = await to_replan(view)
        # The graph shows the Monitor between Execute and what follows.
        await page.goto(f"{view.base}/threads/{thread_id}?tab=graph")
        await expect(page.get_by_test_id("graph-svg").locator('g.node[data-node="Monitor"]')).to_be_visible()

        # A replan: the decision selected, with its signals in the inspector.
        await view.open_thread(thread_id)
        await page.locator(f'{EVENT}[data-type="monitor"]').first.click()
        await expect(page.locator('[data-testid="signal"][data-fired="true"]')).to_have_count(1)
        await view.shot("phase05", "replan")

        # The question, in the panel where approvals are decided.
        await page.locator(f'{EVENT}[data-type="node"]').last.click()  # leave the monitor event
        await to_question(view, thread_id)
        await page.locator(f'{EVENT}[data-type="monitor"]').last.click()
        await expect(page.get_by_test_id("monitor-decision")).to_have_text("ask human")
        await view.shot("phase05", "ask-human")

        # And it is answered from that panel.
        await page.locator('textarea[data-testid="answer-text"]').fill(ANSWER)
        await page.get_by_test_id("answer-send").click()
        values = await view.wait_status(thread_id, "done")
        assert values["replans"] == 1 and values["result_assessment"]["confidence"] == 0.9

    for name in names:
        data = (folder / f"{name}.png").read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 20_000, name
