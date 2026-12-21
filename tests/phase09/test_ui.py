"""Phase 9 in the UI: the active mix (read-only), and rotation, escalation and critic events."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace

from playwright.async_api import expect

from tests.conftest import Script, call, make_settings, text
from tests.phase09.support import (
    cloud,
    limited_server,
    local,
    mix_harness,
    mix_settings,
    one_mix,
    same,
    write_mixes,
)
from tests.ui.kit import UI, browser_page, serving, ui

PAID_SECRET = "sk-paid-0123456789-secret"


@asynccontextmanager
async def mix_ui(settings, models):
    async with mix_harness(settings, models) as h:
        async with serving(h) as (served, port), browser_page() as (page, context):
            view = UI(h, served, port, page, context)
            view.server_task = served.task
            page.on("pageerror", lambda exc: view.errors.append(str(exc)))
            await page.goto(served.security.start_url())
            await expect(page.get_by_test_id("status-bar")).to_be_visible()
            try:
                yield view
            finally:
                served.task = view.server_task
            assert not view.errors, f"the page raised errors: {view.errors}"


async def test_p09_ui_the_settings_page_shows_the_active_mix_read_only_and_the_timeline_shows_an_escalation(tmp_path):
    models = {"a": local("model-a"), "b": local("model-b"), "p": cloud("model-p")}
    path = write_mixes(tmp_path, models, {"free_local": one_mix({**same("a"), "writer": "b"}, ladder=["b", "p"],
                                                               hosts=["127.0.0.1", "api.example"])})
    settings = mix_settings(tmp_path, path, "free_local", MAX_REPLANS="0", PAID_KEY=PAID_SECRET)
    a = Script(*[call("list_files", path=".")] * 3)
    b = Script(call("write_file", path="a.txt", content="x\n"), text("done"))
    async with mix_ui(settings, {"a": a.model, "b": b.model}) as view:
        page = view.page
        await page.goto(view.base + "/settings")
        await expect(page.get_by_test_id("mix-name")).to_have_text("free_local")
        await expect(page.get_by_test_id("mix-free")).to_be_visible()
        rows = page.get_by_test_id("mix-role")
        await expect(rows).to_have_count(3)
        await expect(rows.nth(0).get_by_test_id("mix-model")).to_have_text("model-a")
        await expect(page.locator('[data-role="writer"]').get_by_test_id("mix-model")).to_have_text("model-b")
        await expect(page.locator('[data-role="executor"]').get_by_test_id("mix-ladder")).to_have_text("b")
        await expect(page.get_by_test_id("mix-dropped")).to_contain_text("p")  # the paid model: kept out
        await expect(page.get_by_test_id("mix-guards")).to_contain_text("escalations per run: at most 2")
        await expect(page.get_by_test_id("ladder-max")).to_have_count(0)  # the .env ladder plays no part
        # Read-only: no endpoint form, no model control, and no key anywhere on the page.
        await expect(page.get_by_test_id("mix-panel").locator("input, select, button")).to_have_count(0)
        assert PAID_SECRET not in await page.content()
        saved = await view.post("/api/settings", {"base_url": "http://localhost:9/v1", "model": "x",
                                                  "context_window": 1000}, method="PUT")
        assert saved["status"] == 409
        await view.shot("phase09", "01-settings-mix")

        thread_id = await view.start_run()
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        await page.get_by_test_id("tab-timeline").click()
        moved = page.locator('[data-testid="event"][data-type="escalation"]')
        await expect(moved).to_contain_text("Escalated executor: model-a → model-b")
        await expect(moved).to_contain_text("escalation 1 of 2")
        await moved.scroll_into_view_if_needed()
        await view.shot("phase09", "02-timeline-escalation")


async def test_p09_ui_the_timeline_shows_a_backoff_and_a_rotation(tmp_path):
    async with limited_server({"model-a"}) as base_url:
        models = {"a": local("model-a", base_url=base_url), "b": local("model-b", base_url=base_url)}
        path = write_mixes(tmp_path, models, {"free_local": one_mix(same("a"), ladder=["b"])})
        settings = mix_settings(tmp_path, path, "free_local", RATE_LIMIT_RETRIES="1")
        async with mix_ui(settings, {}) as view:
            page = view.page
            thread_id = await view.start_run()
            await view.wait_status(thread_id, "done")
            await view.open_thread(thread_id)
            await page.get_by_test_id("tab-timeline").click()
            waits = page.locator('[data-testid="event"][data-type="backoff"]')
            await expect(waits.first).to_contain_text("model-a answered 429: waiting")
            turned = page.locator('[data-testid="event"][data-type="rotation"]')
            await expect(turned.first).to_contain_text("Rotated planner: model-a → model-b")
            await view.shot("phase09", "03-timeline-rotation")


async def test_p09_ui_a_critic_concern_is_shown_with_the_call_it_is_about(tmp_path):
    settings = replace(make_settings(tmp_path, safety="sandboxed"), metacognition="full")
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done"))
    script.critics = ["VERDICT: concern\nREASON: the plan does not mention this file"]
    async with ui(tmp_path, script, settings=settings) as view:
        page = view.page
        thread_id = await view.start_run()
        await view.wait_status(thread_id, "awaiting_approval")
        await view.open_thread(thread_id)
        await expect(page.get_by_test_id("pending-reason")).to_contain_text("the critic raised a concern")
        await expect(page.get_by_test_id("critic-concern")).to_have_text(
            "Critic: the plan does not mention this file")
        await view.shot("phase09", "04-critic-concern")
        await page.get_by_test_id("tab-timeline").click()
        await expect(page.locator('[data-testid="event"][data-type="critic"]')).to_contain_text(
            "Critic: concern · write_file")
