"""Approvals: why a call was gated, the per-thread queue, the Inbox, notifications."""

from __future__ import annotations

import asyncio

from playwright.async_api import expect
from pydantic_ai.messages import ModelResponse, ToolCallPart

from tests.conftest import Script, call, text, untrusted_extras
from tests.ui.kit import ui

EVENT = '[data-testid="event"]'


async def test_p04_d06_every_approval_says_why_and_a_tainted_thread_names_the_first_source_and_time(tmp_path):
    script = Script(
        # Thread one, sandboxed: untrusted content comes in, then a write is gated by taint.
        call("fetch_untrusted", url="http://example.test/first"),
        call("fetch_untrusted", url="http://example.test/second"),
        call("write_file", path="a.txt", content="x\n"),
        # Thread two, safe: gated by the tier.
        call("write_file", path="b.txt", content="y\n"),
    )
    async with ui(tmp_path, script, runtime_kwargs=untrusted_extras()) as view:
        page = view.page
        tainted = await view.start_run("read then write")
        values = await view.wait_status(tainted, "awaiting_approval")
        sources = values["taint_sources"]
        assert [s["ref"] for s in sources] == ["http://example.test/first", "http://example.test/second"]
        when = await page.evaluate("(at) => new Date(at * 1000).toLocaleString()", sources[0]["at"])

        await view.open_thread(tainted)
        reason = page.get_by_test_id("pending-reason")
        await expect(reason).to_contain_text("untrusted content has entered this thread")
        await expect(reason).to_contain_text(f"first source: web http://example.test/first at {when}")
        await expect(reason).not_to_contain_text("second")

        # The same reason on the approval's event, in the timeline and in the inspector.
        request = page.locator(f'{EVENT}[data-type="approval_request"]')
        await expect(request).to_contain_text("first source: web http://example.test/first")
        await request.click()
        await expect(page.get_by_test_id("approval-why")).to_contain_text(
            f"first source: web http://example.test/first at {when}")
        await expect(page.get_by_test_id("approval-who")).to_have_text("waiting on you")

        by_tier = await view.start_run("just write", safety="safe")
        await view.wait_status(by_tier, "awaiting_approval")
        await view.open_thread(by_tier)
        await expect(page.get_by_test_id("pending-reason")).to_have_text(
            "the safety tier asks before this kind of action")

        # And in the Inbox, for both.
        await page.goto(f"{view.base}/inbox")
        items = page.get_by_test_id("inbox-item")
        await expect(items).to_have_count(2)
        await expect(page.locator(f'[data-testid="inbox-item"][data-thread="{tainted}"]')
                     .get_by_test_id("inbox-reason")).to_contain_text(
            f"first source: web http://example.test/first at {when}")
        await expect(page.locator(f'[data-testid="inbox-item"][data-thread="{by_tier}"]')
                     .get_by_test_id("inbox-reason")).to_contain_text("safety tier")

        # After a decision the inspector says who decided.
        await view.open_thread(by_tier)
        await page.get_by_test_id("approve").click()
        await view.wait_status(by_tier, "awaiting_approval", "done", "failed")
        await page.locator(f'{EVENT}[data-type="approval_decision"]').click()
        await expect(page.get_by_test_id("approval-who")).to_have_text("approve, by the user")
        await expect(page.get_by_test_id("approval-why")).to_contain_text("safety tier")


def three_writes() -> ModelResponse:
    return ModelResponse(parts=[
        ToolCallPart("write_file", {"path": f"{name}.txt", "content": f"{name}\n"}, tool_call_id=f"call_{name}")
        for name in ("one", "two", "three")
    ])


async def test_p04_d07_three_pending_items_are_listed_and_decided_by_keyboard_and_enter_does_not_approve(tmp_path):
    script = Script(three_writes(), text("finished"))
    async with ui(tmp_path, script, safety="safe") as view:
        page = view.page
        thread_id = await view.start_run("write three files", safety="safe")
        await view.wait_status(thread_id, "awaiting_approval")
        await view.open_thread(thread_id)
        work = view.h.workspace(thread_id)

        pending = page.get_by_test_id("pending-call")
        await expect(pending).to_have_count(3)
        await expect(page.get_by_test_id("pending-count")).to_contain_text("3 items")
        for index, name in enumerate(("one", "two", "three")):
            await expect(pending.nth(index).get_by_test_id("pending-args")).to_contain_text(f"{name}.txt")
        await expect(pending.nth(0)).to_have_attribute("data-current", "true")
        await expect(page.get_by_test_id("approval-keys")).to_contain_text("approve")

        async def decided() -> list[str]:
            return [e.data["decision"] for e in await view.h.events(thread_id) if e.type == "approval_decision"]

        # Enter, with nothing focused and with the Approve button focused, approves nothing.
        await page.keyboard.press("Enter")
        await pending.nth(0).get_by_test_id("approve").focus()
        await page.keyboard.press("Enter")
        await asyncio.sleep(0.4)
        await expect(page.get_by_test_id("pending-choice")).to_have_count(0)
        assert await decided() == [] and not list(work.glob("*.txt"))
        assert (await view.wait_status(thread_id, "awaiting_approval"))["status"] == "awaiting_approval"

        # j / k move through the queue.
        await page.keyboard.press("j")
        await expect(pending.nth(1)).to_have_attribute("data-current", "true")
        await page.keyboard.press("k")
        await expect(pending.nth(0)).to_have_attribute("data-current", "true")

        # a: approve the first; the queue moves to the second.
        await page.keyboard.press("a")
        await expect(pending.nth(0).get_by_test_id("pending-choice")).to_have_text("approved")
        await expect(pending.nth(1)).to_have_attribute("data-current", "true")
        assert await decided() == []  # nothing runs until all three are decided

        # r: reject the second, with a reason typed for the model.
        await page.keyboard.press("r")
        await expect(page.locator('input[data-testid="reject-reason"]')).to_be_focused()
        await page.keyboard.type("not that one")
        await page.keyboard.press("Enter")
        await expect(pending.nth(1).get_by_test_id("pending-choice")).to_have_text("rejected")
        await expect(pending.nth(2)).to_have_attribute("data-current", "true")

        # a: approve the third. All are decided, so the run continues.
        await page.keyboard.press("a")
        values = await view.wait_status(thread_id, "done")
        assert values["result"] == "finished"
        assert sorted(p.name for p in work.glob("*.txt")) == ["one.txt", "three.txt"]
        assert await decided() == ["approve", "reject", "approve"]
        await expect(page.get_by_test_id("approval-panel")).to_have_count(0)
        told = [str(p.content) for m in script.requests[-1][1] for p in m.parts
                if p.part_kind == "tool-return" and p.tool_call_id == "call_two"]
        assert told == ["not that one"]


async def test_p04_d08_inbox_lists_approvals_from_two_threads_and_the_counts_match(tmp_path):
    script = Script(call("write_file", path="a.txt", content="a\n"), call("write_file", path="b.txt", content="b\n"),
                    text("first done"), text("second done"))
    async with ui(tmp_path, script, safety="safe") as view:
        page = view.page
        await page.goto(f"{view.base}/inbox")
        await expect(page.get_by_test_id("inbox-empty")).to_be_visible()
        await expect(page.get_by_test_id("inbox-count")).to_have_count(0)
        assert await page.title() == "Agent"

        first = await view.start_run("task alpha", safety="safe")
        await view.wait_status(first, "awaiting_approval")
        second = await view.start_run("task beta", safety="safe")
        await view.wait_status(second, "awaiting_approval")

        items = page.get_by_test_id("inbox-item")
        await expect(items).to_have_count(2)  # the list refreshes by itself
        assert {await items.nth(i).get_attribute("data-thread") for i in range(2)} == {first, second}
        await expect(page.locator(f'[data-testid="inbox-item"][data-thread="{first}"]')).to_contain_text("task alpha")
        await expect(page.locator(f'[data-testid="inbox-item"][data-thread="{second}"]')).to_contain_text("b.txt")
        await expect(page.get_by_test_id("inbox-count")).to_have_text("2")
        await expect(page).to_have_title("(2) Agent")

        # The count is on every page, not only the Inbox.
        await view.open_thread(first)
        await expect(page.get_by_test_id("inbox-count")).to_have_text("2")
        await expect(page).to_have_title("(2) Agent")
        await page.get_by_test_id("nav-inbox").click()

        # Deciding an item removes it and continues its thread.
        await page.locator(f'[data-testid="inbox-item"][data-thread="{first}"]').get_by_test_id("inbox-approve").click()
        await expect(items).to_have_count(1)
        await expect(items).to_have_attribute("data-thread", second)
        await expect(page.get_by_test_id("inbox-count")).to_have_text("1")
        await expect(page).to_have_title("(1) Agent")
        await view.wait_status(first, "done")
        assert len(list(view.h.workspace(first).glob("*.txt"))) == 1

        await items.get_by_test_id("inbox-reject").click()
        await expect(page.get_by_test_id("inbox-empty")).to_be_visible()
        await expect(page.get_by_test_id("inbox-count")).to_have_count(0)
        await expect(page).to_have_title("Agent")
        await view.wait_status(second, "done")
        assert not list(view.h.workspace(second).glob("*.txt"))


FAKE_NOTIFICATION = """
(() => {
    window.__asked = 0
    window.__shown = []
    class FakeNotification {
        constructor(title, options) { window.__shown.push([title, options && options.body]) }
        static get permission() { return sessionStorage.getItem('__perm') || 'default' }
        static requestPermission() {
            window.__asked += 1
            sessionStorage.setItem('__perm', 'granted')
            return Promise.resolve('granted')
        }
    }
    window.Notification = FakeNotification
})()
"""


async def test_p04_d09_browser_notifications_are_off_until_enabled_with_a_click(tmp_path):
    script = Script(call("write_file", path="a.txt", content="a\n"), call("write_file", path="b.txt", content="b\n"),
                    call("write_file", path="c.txt", content="c\n"))
    async with ui(tmp_path, script, safety="safe") as view:
        page = view.page
        await view.context.add_init_script(FAKE_NOTIFICATION)
        await page.goto(f"{view.base}/inbox")
        await expect(page.get_by_test_id("notify-state")).to_contain_text("off")

        # An approval arrives: no permission is asked for and nothing is shown.
        first = await view.start_run("task alpha", safety="safe")
        await view.wait_status(first, "awaiting_approval")
        await expect(page.get_by_test_id("inbox-item")).to_have_count(1)
        for path in ("/", f"/threads/{first}", "/inbox"):  # visiting pages never asks either
            await page.goto(view.base + path)
            await expect(page.get_by_test_id("inbox-count")).to_have_text("1")
        assert await page.evaluate("() => [window.__asked, window.__shown.length]") == [0, 0]
        assert await page.evaluate("() => localStorage.getItem('notify')") is None

        # One click turns them on.
        await page.get_by_test_id("notify-enable").click()
        await expect(page.get_by_test_id("notify-state")).to_contain_text("on")
        assert await page.evaluate("() => window.__asked") == 1

        second = await view.start_run("task beta", safety="safe")
        await view.wait_status(second, "awaiting_approval")
        await expect(page.get_by_test_id("inbox-item")).to_have_count(2)
        shown = await page.evaluate("() => window.__shown")
        assert len(shown) == 1 and shown[0][0] == "Agent: approval needed" and "write_file" in shown[0][1]
        assert "task beta" in shown[0][1]

        # And one click turns them off again.
        await page.get_by_test_id("notify-disable").click()
        await expect(page.get_by_test_id("notify-state")).to_contain_text("off")
        third = await view.start_run("task gamma", safety="safe")
        await view.wait_status(third, "awaiting_approval")
        await expect(page.get_by_test_id("inbox-item")).to_have_count(3)
        assert await page.evaluate("() => window.__shown.length") == 1
