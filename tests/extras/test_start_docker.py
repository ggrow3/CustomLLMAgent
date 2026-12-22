"""The Start Docker button on the Health page. No test here starts the real Docker Desktop."""

from __future__ import annotations

import asyncio

from playwright.async_api import expect

from app.sandbox import SandboxError
from app.server import health as health_checks
from tests.phase13.support import remote
from tests.ui.kit import all_ok, ui


class FakeDocker:
    """Docker that is down until it is asked to start (or refuses to)."""

    def __init__(self, *, comes_up: bool = True, detail: str = "") -> None:
        self.running, self.asked, self.comes_up, self.detail = False, 0, comes_up, detail

    async def health(self) -> list[dict]:
        rows = await all_ok()
        if not self.running:
            rows[2] = {"id": "docker", "name": "Docker", "ok": False, "detail": "not running",
                       "fix": "Start Docker Desktop. Shell commands only run in the sandbox container."}
        return rows

    async def start(self) -> tuple[bool, str]:
        self.asked += 1
        if not self.comes_up:
            return False, self.detail
        self.running = True
        return True, "Docker Desktop is starting. It takes up to a minute to be ready."


def docker_row(page):
    return page.locator('[data-testid="health-row"][data-id="docker"]')


async def test_start_docker_button_starts_docker_and_the_row_turns_green(tmp_path):
    fake = FakeDocker()
    async with ui(tmp_path, health=fake.health, start_docker=fake.start) as view:
        page = view.page
        await page.get_by_test_id("nav-health").click()
        await expect(docker_row(page)).to_have_attribute("data-ok", "false")
        button = page.get_by_test_id("docker-start")
        await expect(button).to_be_visible()
        # Only the Docker row has the button.
        await expect(page.get_by_test_id("docker-start")).to_have_count(1)
        await view.shot("extras", "health-docker-down")
        assert fake.asked == 0  # nothing is started until the click
        await button.click()
        await expect(docker_row(page)).to_have_attribute("data-ok", "true", timeout=10_000)
        await expect(page.get_by_test_id("docker-start-note")).to_have_text("Docker is running.")
        await expect(page.get_by_test_id("docker-start")).to_have_count(0)
        assert fake.asked == 1
        await view.shot("extras", "health-docker-started")


async def test_start_docker_button_says_why_when_docker_cannot_be_started(tmp_path):
    fake = FakeDocker(comes_up=False, detail="Docker is not installed: the `docker` command was not found.")
    async with ui(tmp_path, health=fake.health, start_docker=fake.start) as view:
        page = view.page
        await page.get_by_test_id("nav-health").click()
        await page.get_by_test_id("docker-start").click()
        await expect(page.get_by_test_id("docker-start-note")).to_have_text(fake.detail)
        await expect(docker_row(page)).to_have_attribute("data-ok", "false")
        await expect(page.get_by_test_id("docker-start")).to_be_enabled()  # it can be tried again
        # With Docker up there is no button at all.
        fake.running = True
        await page.get_by_test_id("health-refresh").click()
        await expect(docker_row(page)).to_have_attribute("data-ok", "true")
        await expect(page.get_by_test_id("docker-start")).to_have_count(0)


async def test_start_docker_is_refused_on_a_remote_server_and_needs_more_than_read(tmp_path):
    fake = FakeDocker()
    async with remote(tmp_path, app_kwargs={"start_docker": fake.start}) as r:
        alice = await r.signed_in("alice")
        refused = await alice.post("/health/docker/start", {})
        assert refused.status_code == 403 and refused.json()["guard"] == "deploy"
        reader = r.caller((await alice.make_key("read"))["value"])
        assert (await reader.post("/health/docker/start", {})).json()["guard"] == "scope"
        assert (await r.caller().http.post("/api/v1/health/docker/start", json={},
                                           headers={"Origin": r.base})).status_code == 401
        assert fake.asked == 0


async def test_start_docker_helper_reports_each_outcome(monkeypatch):
    calls: list[tuple[str, ...]] = []

    def docker(running: bool, result):
        async def is_running() -> bool:
            return running

        async def run(*args: str, timeout: float | None = None):
            calls.append(args)
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(health_checks, "docker_running", is_running)
        monkeypatch.setattr(health_checks, "_exec", run)

    docker(True, (0, ""))
    assert await health_checks.start_docker() == (False, "Docker is already running.")
    assert calls == []  # a running Docker is left alone

    docker(False, (0, ""))
    started, detail = await health_checks.start_docker()
    assert started and "starting" in detail
    assert calls == [("docker", "desktop", "start", "--detach")]  # asked, not waited for

    docker(False, (1, "docker: 'desktop' is not a docker command.\nSee 'docker --help'"))
    started, detail = await health_checks.start_docker()
    assert not started and "See 'docker --help'" in detail and "Start Docker yourself" in detail

    docker(False, SandboxError("Docker is not installed (the `docker` command was not found)"))
    assert await health_checks.start_docker() == (
        False, "Docker is not installed: the `docker` command was not found.")

    docker(False, asyncio.TimeoutError())
    started, detail = await health_checks.start_docker()
    assert not started and "did not answer" in detail
