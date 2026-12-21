"""The UI shell, the new-run form, Health, settings, themes, screenshots."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from playwright.async_api import expect

from app.config import Endpoint, load_settings
from app.server import health as health_checks
from tests.conftest import Script, call, harness, make_settings, text
from tests.ui.kit import SHOTS, all_ok, browser_page, serving, ui

ROOT = Path(__file__).resolve().parents[2]


async def test_p03_d01_check_builds_the_frontend_and_the_ui_loads_from_dist(tmp_path):
    check = (ROOT / "scripts" / "check.ps1").read_text(encoding="utf-8")
    build, tests = check.index("run build"), check.index("pytest")
    assert "npm --prefix ui ci" in check and build < tests, "the check must build the frontend before the tests"

    index = ROOT / "ui" / "dist" / "index.html"
    assert index.is_file(), "ui/dist is missing: the check command builds it"
    async with ui(tmp_path) as view:
        served: list[str] = []
        view.page.on("response", lambda r: served.append(r.url) if r.status == 200 else None)
        await view.page.goto(view.base + "/")
        await expect(view.page.get_by_test_id("status-bar")).to_be_visible()
        html = await (await view.page.request.get(view.base + "/")).text()
        assert html == index.read_text(encoding="utf-8")
        scripts = [u for u in served if "/assets/" in u and u.endswith(".js")]
        assert scripts and all((ROOT / "ui" / "dist" / u.split(str(view.port) + "/")[1]).is_file() for u in scripts)


async def test_p03_d02_four_regions_thread_list_and_a_thread_url_that_survives_reload(tmp_path):
    script = Script(call("write_file", path="a.txt", content="hi\n"), text("wrote a.txt"))
    async with ui(tmp_path, script) as view:
        thread_id = await view.start_run("write a greeting file")
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        page = view.page
        for region in ("status-bar", "thread-list", "run-view", "inspector"):
            await expect(page.get_by_test_id(region)).to_be_visible()

        item = page.get_by_test_id("thread-item")
        await expect(item).to_have_count(1)
        await expect(item).to_contain_text("write a greeting file")
        await expect(item.get_by_test_id("thread-mode")).to_have_text("coding")
        await expect(item.get_by_test_id("thread-status")).to_have_text("finished")
        await expect(item.get_by_test_id("thread-cost")).to_have_text("local, no charge")

        # The inspector region collapses and comes back.
        await page.get_by_test_id("inspector-toggle").click()
        await expect(page.get_by_test_id("inspector")).to_have_count(0)
        await page.get_by_test_id("inspector-toggle").click()

        # The thread has a stable URL: a reload shows the same thread.
        await page.goto(view.base + "/")
        await item.click()
        await expect(page).to_have_url(f"{view.base}/threads/{thread_id}")
        await page.reload()
        await expect(page).to_have_url(f"{view.base}/threads/{thread_id}")
        await expect(page.get_by_test_id("thread-task")).to_have_text("write a greeting file")
        await expect(page.get_by_test_id("event").first).to_be_visible()


async def test_p03_d03_new_run_form_starts_a_coding_run_and_labels_later_options(tmp_path):
    script = Script(call("write_file", path="made.txt", content="by the form\n"), text("done"))
    async with ui(tmp_path, script) as view:
        page = view.page
        await page.get_by_test_id("new-run").click()
        await expect(page).to_have_url(view.base + "/new")

        # Options that are not built yet are shown, disabled, with their phase.
        # (Research arrived in Phase 7; it is tested in tests/phase07.)
        for value, phase in (("writing", 8),):
            option = page.locator(f'[data-testid="mode-option"][data-value="{value}"]')
            await expect(option).to_contain_text(f"arrives in Phase {phase}")
            await expect(option.get_by_role("radio")).to_have_attribute("aria-disabled", "true")
        custom = page.locator('[data-testid="policy-option"][data-value="custom"]')
        await expect(custom).to_contain_text("arrives in Phase 8")
        await expect(custom.get_by_role("radio")).to_have_attribute("aria-disabled", "true")
        later = await page.get_by_test_id("later-option").all_inner_texts()
        assert [" ".join(t.split()) for t in later] == [
            "Style arrives in Phase 8",
            "Source thread arrives in Phase 8", "Mix arrives in Phase 9",
        ]
        # The server was started with `sandboxed`: the looser tier cannot be picked.
        autonomous = page.locator('[data-testid="safety-option"][data-value="autonomous"]').get_by_role("radio")
        await expect(autonomous).to_have_attribute("aria-disabled", "true")
        await expect(page.locator('[data-testid="mode-option"][data-value="coding"]').get_by_role("radio")
                     ).to_have_attribute("aria-checked", "true")

        start = page.get_by_test_id("start-run")
        await expect(start).to_be_disabled()  # no prompt yet
        await page.get_by_test_id("task-input").fill("make the file")
        sandboxed = page.locator('[data-testid="safety-option"][data-value="sandboxed"]').get_by_role("radio")
        await sandboxed.click()
        await expect(sandboxed).to_have_attribute("aria-checked", "true")
        await start.click()

        await expect(page).to_have_url(__import__("re").compile(r"/threads/[0-9a-f]{12}$"))
        thread_id = page.url.rsplit("/", 1)[1]
        values = await view.wait_status(thread_id, "done")
        assert values["mode"] == "coding" and values["task"] == "make the file"
        assert (view.h.workspace(thread_id) / "made.txt").read_text(encoding="utf-8") == "by the form\n"
        await expect(page.get_by_test_id("run-status")).to_have_text("finished")

        # The server refuses what the form does not offer.
        for body, status in (({"task": "x", "mode": "writing"}, 400), ({"task": "x", "safety": "autonomous"}, 403)):
            assert (await view.post("/api/threads", body))["status"] == status


async def test_p03_d04_health_page_shows_pass_fail_with_a_fix_and_blocks_a_run(tmp_path):
    async def docker_down():
        rows = await all_ok()
        rows[2] = {"id": "docker", "name": "Docker", "ok": False, "detail": "not running",
                   "fix": "Start Docker Desktop. Shell commands only run in the sandbox container."}
        rows[3] = {**rows[3], "ok": False, "detail": "cannot be checked while Docker is down",
                   "fix": "Build it: docker build -t agent-sandbox:latest sandbox"}
        return rows

    async with ui(tmp_path, health=docker_down) as view:
        page = view.page
        await page.get_by_test_id("nav-health").click()
        rows = page.get_by_test_id("health-row")
        await expect(rows).to_have_count(4)
        assert [await r.get_attribute("data-id") for r in await rows.all()] == [
            "endpoint", "api_key", "docker", "sandbox_image"]
        assert [await r.get_attribute("data-ok") for r in await rows.all()] == ["true", "true", "false", "false"]
        docker = page.locator('[data-testid="health-row"][data-id="docker"]')
        await expect(docker).to_contain_text("not running")
        await expect(docker.get_by_test_id("health-fix")).to_contain_text("Start Docker Desktop")
        await expect(page.locator('[data-id="endpoint"] [data-testid="health-fix"]')).to_have_count(0)

        # The form says which dependency blocks the run, and cannot be sent.
        await page.goto(view.base + "/new")
        await page.get_by_test_id("task-input").fill("anything")
        await expect(page.get_by_test_id("start-blocked")).to_contain_text("Docker: not running")
        await expect(page.get_by_test_id("start-run")).to_be_disabled()
        # And the server refuses, whatever the form does.
        refused = await view.post("/api/threads", {"task": "anything"})
        assert refused["status"] == 409 and "Docker" in refused["body"]["error"]
        assert await view.h.runtime.threads.all(view.h.settings.user_id) == []

    # The real checks: an endpoint nobody listens on fails with a fix; a remote
    # endpoint without a key fails the key row.
    dead = make_settings(tmp_path / "dead", endpoint=Endpoint("http://127.0.0.1:9/v1", "m", None, 8192, None, None))
    row = await health_checks.check_endpoint(dead)
    assert row["ok"] is False and "Start the model server" in row["fix"]
    remote = make_settings(tmp_path / "r", endpoint=Endpoint("https://api.example.com/v1", "m", None, 8192, None, None))
    assert health_checks.check_key(remote)["ok"] is False
    assert health_checks.check_key(dead)["ok"] is True  # local: no key needed
    assert [r["id"] for r in health_checks.blocking([row])] == ["endpoint"]


async def test_p03_d14_settings_change_the_model_for_new_runs_and_the_test_button_reports(tmp_path, fake_server):
    from tests.conftest import FakeOpenAI

    endpoint = Endpoint(fake_server, "first-model", None, 8192, None, None)
    settings = make_settings(tmp_path, endpoint=endpoint, safety="sandboxed")
    async with harness(settings, Script()) as h:
        from app.llm_factory import build_endpoint_model

        h.runtime.model = build_endpoint_model(endpoint)  # the real HTTP path
        async with serving(h, rebuild_model=True) as (served, port), browser_page() as (page, _):
            await page.goto(served.security.start_url())
            await page.get_by_test_id("nav-settings").click()
            model = page.get_by_test_id("settings-model")
            await expect(model).to_have_value("first-model")
            await expect(page.get_by_test_id("settings-key")).to_contain_text("Key missing")

            # The test button: one completion and one tool-call probe, both pass.
            await page.get_by_test_id("settings-test").click()
            await expect(page.get_by_test_id("probe-completion")).to_have_attribute("data-ok", "true")
            await expect(page.get_by_test_id("probe-tool")).to_have_attribute("data-ok", "true")

            await model.fill("second-model")
            await page.get_by_test_id("settings-save").click()
            await expect(page.get_by_test_id("settings-saved")).to_be_visible()

            # A new run uses the new model.
            FakeOpenAI.requests.clear()
            await page.goto(f"http://127.0.0.1:{port}/new")
            await page.get_by_test_id("task-input").fill("write the greeting")
            await page.locator('[data-testid="safety-option"][data-value="sandboxed"]').get_by_role("radio").click()
            await page.get_by_test_id("start-run").click()
            await expect(page.get_by_test_id("run-status")).to_have_text("finished")
            assert FakeOpenAI.requests and {r["body"]["model"] for r in FakeOpenAI.requests} == {"second-model"}
            await expect(page.get_by_test_id("guard-model")).to_contain_text("second-model")

            # The edit went to the override file, which the next start reads. .env is untouched.
            override = json.loads((settings.data_dir / "settings.local.json").read_text(encoding="utf-8"))
            assert override["model"] == "second-model"
            again = load_settings({"BASE_URL": fake_server, "MODEL": "first-model", "DATA_DIR": str(settings.data_dir)})
            assert again.endpoint.model == "second-model"

            # A broken endpoint: the test button reports the exact failure.
            await page.goto(f"http://127.0.0.1:{port}/settings")
            await page.get_by_test_id("settings-base-url").fill("http://127.0.0.1:9/v1")
            await page.get_by_test_id("settings-save").click()
            await expect(page.get_by_test_id("settings-saved")).to_be_visible()
            await page.get_by_test_id("settings-test").click()
            failed = page.get_by_test_id("probe-completion")
            await expect(failed).to_have_attribute("data-ok", "false", timeout=30_000)
            await expect(failed).to_contain_text("Error")

            # A remote endpoint cannot be set from the UI.
            await page.get_by_test_id("settings-base-url").fill("https://api.example.com/v1")
            await page.get_by_test_id("settings-save").click()
            await expect(page.get_by_test_id("settings-save-error")).to_contain_text("must be set in .env")


async def test_p03_d22_model_endpoint_down_shows_an_error_with_retry_not_a_blank_view(tmp_path):
    endpoint = Endpoint("http://127.0.0.1:9/v1", "m", None, 8192, None, None)
    settings = make_settings(tmp_path, endpoint=endpoint, safety="sandboxed")
    async with harness(settings, Script()) as h:
        from app.llm_factory import build_endpoint_model

        h.runtime.model = build_endpoint_model(endpoint)
        calls = {"n": 0}

        async def flaky_health():
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("the health check itself broke")
            return await health_checks.run_checks(h.runtime.settings) if calls["n"] == 2 else await all_ok()

        async with serving(h, health=flaky_health) as (served, port), browser_page() as (page, _):
            await page.goto(served.security.start_url())
            # A view whose request fails says so and offers retry.
            await page.get_by_test_id("nav-health").click()
            await expect(page.get_by_test_id("health-error")).to_contain_text("could not be run")
            await page.get_by_test_id("health-error").get_by_role("button", name="Retry").click()
            endpoint_row = page.locator('[data-testid="health-row"][data-id="endpoint"]')
            await expect(endpoint_row).to_have_attribute("data-ok", "false")
            await expect(endpoint_row.get_by_test_id("health-fix")).to_contain_text("Start the model server")

            # A run against the dead endpoint ends as a visible failure, not a blank page.
            await page.goto(f"http://127.0.0.1:{port}/new")
            await page.get_by_test_id("task-input").fill("try it")
            await page.locator('[data-testid="safety-option"][data-value="sandboxed"]').get_by_role("radio").click()
            await page.get_by_test_id("start-run").click()
            await expect(page.get_by_test_id("run-status")).to_have_text("failed", timeout=30_000)
            await expect(page.get_by_test_id("run-error")).to_contain_text("Error")
            await expect(page.get_by_test_id("event").last).to_contain_text("Run ended: failed")
            assert (await page.get_by_test_id("timeline").inner_text()).strip()

            # An unknown thread is an error state with retry as well.
            await page.goto(f"http://127.0.0.1:{port}/threads/nosuchthread")
            await expect(page.get_by_test_id("thread-error")).to_contain_text("no thread")
            await expect(page.get_by_test_id("thread-error").get_by_role("button", name="Retry")).to_be_visible()


async def test_p03_d23_light_and_dark_themes_render_and_the_toggle_persists(tmp_path):
    async with ui(tmp_path) as view:
        page = view.page

        async def colours():
            return await page.evaluate(
                "() => [getComputedStyle(document.body).backgroundColor, getComputedStyle(document.body).color,"
                " document.body.classList.contains('body--dark')]")

        light = await colours()
        assert light[2] is False  # the browser prefers light, and the UI follows it
        await page.get_by_test_id("theme-toggle").click()
        dark = await colours()
        assert dark[2] is True and dark[0] != light[0] and dark[1] != light[1]
        await expect(page.get_by_test_id("thread-list")).to_be_visible()

        await page.reload()  # the manual choice persists
        await expect(page.get_by_test_id("status-bar")).to_be_visible()
        assert await colours() == dark
        await page.get_by_test_id("theme-toggle").click()
        await page.reload()
        await expect(page.get_by_test_id("status-bar")).to_be_visible()
        assert await colours() == light

    # With no saved choice, the system setting decides.
    async with harness(make_settings(tmp_path / "d"), Script()) as h, serving(h) as (served, _):
        async with browser_page(color_scheme="dark") as (page, _c):
            await page.goto(served.security.start_url())
            await expect(page.get_by_test_id("status-bar")).to_be_visible()
            assert await page.evaluate("() => document.body.classList.contains('body--dark')") is True


async def test_p03_d24_screenshots_of_run_view_new_run_form_and_health_page_are_saved(tmp_path):
    script = Script(
        call("write_file", path="hello.py", content="def hello():\n    return 'hello'\n"),
        text("Created hello.py with a hello() function."),
    )
    wanted = ["run-view", "run-view-graph", "new-run", "health"]
    for name in wanted:
        (SHOTS / "phase03" / f"{name}.png").unlink(missing_ok=True)
    async with ui(tmp_path, script, safety="safe") as view:
        page = view.page
        thread_id = await view.start_run("create hello.py with a hello() function", safety="safe")
        await view.wait_status(thread_id, "awaiting_approval")
        await view.open_thread(thread_id)
        await expect(page.get_by_test_id("approval-panel")).to_be_visible()
        await view.shot("phase03", "run-view")
        await page.get_by_test_id("approve").click()
        await view.wait_status(thread_id, "done")
        await page.get_by_test_id("tab-graph").click()
        await expect(page.locator('[data-testid="graph-svg"] g.node').first).to_be_visible()
        await view.shot("phase03", "run-view-graph")
        await page.goto(view.base + "/new")
        await expect(page.get_by_test_id("start-run")).to_be_visible()
        await page.get_by_test_id("task-input").fill("add a test for hello()")
        await view.shot("phase03", "new-run")
        await page.goto(view.base + "/health")
        await expect(page.get_by_test_id("health-row").first).to_be_visible()
        await view.shot("phase03", "health")
        assert await page.evaluate("() => document.body.classList.contains('body--dark')") is False
    for name in wanted:
        shot = SHOTS / "phase03" / f"{name}.png"
        assert shot.is_file() and shot.stat().st_size > 10_000, name
        assert shot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        # Fixed size: 1440 x 900.
        assert int.from_bytes(shot.read_bytes()[16:20], "big") == 1440
        assert int.from_bytes(shot.read_bytes()[20:24], "big") == 900
    await asyncio.sleep(0)
