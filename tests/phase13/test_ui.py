"""Phase 13 in the browser: sign-in, per-user threads and costs, API key management."""

from __future__ import annotations

import asyncio
import re
from contextlib import asynccontextmanager

from playwright.async_api import expect

from app.server import free_port
from tests.conftest import Script, text
from tests.phase13.support import PASSWORDS, Caller, remote_settings
from tests.ui.kit import ui

ITEM = '[data-testid="thread-item"]'


def two_runs() -> Script:
    return Script(text("alice's plan"), text("done"), text("bob's plan"), text("done"),
                  text("a third plan"), text("done"))


@asynccontextmanager
async def remote_ui(tmp_path, script: Script | None = None):
    """A remote-mode server and a browser that nobody has signed in to yet."""
    port = free_port()
    settings = remote_settings(tmp_path, port, safety="sandboxed")
    async with ui(tmp_path, script, settings=settings, sign_in=False, port=port) as view:
        yield view


async def sign_in(view, user: str) -> None:
    page = view.page
    await page.goto(f"{view.base}/")
    await expect(page.get_by_test_id("login-form")).to_be_visible()
    await page.get_by_test_id("login-user").fill(user)
    await page.get_by_test_id("login-password").fill(PASSWORDS[user])
    await page.get_by_test_id("login-submit").click()
    await expect(page.get_by_test_id("signed-in-user")).to_contain_text(user)


async def wait_done(view, thread_id: str) -> None:
    await view.wait_status(thread_id, "done")


async def test_p13_d02_the_sign_in_page_is_all_an_unsigned_browser_gets(tmp_path):
    async with remote_ui(tmp_path) as view:
        page = view.page
        # Any address shows the sign-in page: no shell, no thread list, nothing of anyone's.
        for path in ("/", "/costs", "/keys", "/threads/0123456789ab"):
            await page.goto(view.base + path)
            await expect(page.get_by_test_id("login-form")).to_be_visible()
            await expect(page.get_by_test_id("status-bar")).to_have_count(0)
            await expect(page.get_by_test_id("thread-list")).to_have_count(0)
        await view.shot("phase13", "login")
        # A wrong password: said plainly, without saying which half was wrong, and still signed out.
        await page.get_by_test_id("login-user").fill("alice")
        await page.get_by_test_id("login-password").fill("not the password")
        await page.get_by_test_id("login-submit").click()
        await expect(page.get_by_test_id("login-error")).to_have_text("That user name and password do not match.")
        await expect(page.get_by_test_id("status-bar")).to_have_count(0)
        await view.shot("phase13", "login-refused")
        # The password field is a password field, and the browser may offer to fill it.
        await expect(page.get_by_test_id("login-password")).to_have_attribute("type", "password")
        await expect(page.get_by_test_id("login-password")).to_have_attribute("autocomplete", "current-password")
        # The right one: the shell, with who is signed in.
        await page.get_by_test_id("login-password").fill(PASSWORDS["alice"])
        await page.get_by_test_id("login-submit").click()
        await expect(page.get_by_test_id("status-bar")).to_be_visible()
        who = page.get_by_test_id("signed-in-user")
        await expect(who).to_have_text(re.compile(r"admin\s*alice"))
        await expect(page.get_by_test_id("threads-empty")).to_be_visible()
        # The session cookie is not readable by the page's scripts.
        assert "agent_session" not in await page.evaluate("document.cookie")
        # Signing out goes back to the sign-in page, and the session is gone on the server too.
        await page.get_by_test_id("sign-out").click()
        await expect(page.get_by_test_id("login-form")).to_be_visible()
        assert await page.evaluate("fetch('/api/v1/threads').then(r => r.status)") == 401
        await page.reload()
        await expect(page.get_by_test_id("login-form")).to_be_visible()


async def test_p13_d05_each_user_sees_their_own_threads_and_costs(tmp_path):
    async with remote_ui(tmp_path, two_runs()) as view:
        page = view.page
        await sign_in(view, "alice")
        hers = await view.start_run("alice's own task")
        await wait_done(view, hers)
        await expect(page.locator(ITEM)).to_have_count(1)
        await expect(page.locator(ITEM)).to_contain_text("alice's own task")
        await view.shot("phase13", "threads-alice")
        await page.get_by_test_id("sign-out").click()
        await expect(page.get_by_test_id("login-form")).to_be_visible()

        # Bob signs in on the same browser: none of alice's threads, and her thread's address shows nothing of it.
        await sign_in(view, "bob")
        await expect(page.get_by_test_id("signed-in-user")).to_have_text(re.compile(r"user\s*bob"))
        await expect(page.get_by_test_id("threads-empty")).to_be_visible()
        await expect(page.locator(ITEM)).to_have_count(0)
        await page.goto(f"{view.base}/threads/{hers}")
        await expect(page.get_by_test_id("status-bar")).to_be_visible()
        await expect(page.get_by_text("alice's own task")).to_have_count(0)
        await expect(page.get_by_text("no thread")).to_be_visible()
        his = await view.start_run("bob's own task")
        await wait_done(view, his)
        await page.goto(f"{view.base}/")
        await expect(page.locator(ITEM)).to_have_count(1)
        await expect(page.locator(ITEM)).to_contain_text("bob's own task")
        await view.shot("phase13", "threads-bob")
        # His costs: his one thread. No table of users, which is for an admin.
        await page.goto(f"{view.base}/costs")
        await expect(page.get_by_test_id("cost-totals")).to_be_visible()
        await expect(page.locator('[data-testid="cost-total-tile"][data-period="all_time"]')).to_contain_text("1 thread(s)")
        await expect(page.locator('[data-testid="cost-thread"] option')).to_have_count(1)
        await expect(page.get_by_test_id("costs-by-key")).to_be_visible()
        await expect(page.get_by_test_id("costs-by-user")).to_have_count(0)
        await expect(page.get_by_text("alice")).to_have_count(0)
        await view.shot("phase13", "costs-bob")
        # Memory: his own, which is empty.
        await page.goto(f"{view.base}/memory")
        await expect(page.get_by_test_id("status-bar")).to_be_visible()
        await expect(page.get_by_text("Lisbon")).to_have_count(0)
        # Model control is shown; changing it is refused, with the reason on screen (no admin).
        assert (await view.post("/api/v1/models/guards", {"local_only": True}))["status"] == 403
        await page.get_by_test_id("sign-out").click()

        # Alice, the admin, sees a row per user: figures only.
        await sign_in(view, "alice")
        await page.goto(f"{view.base}/costs")
        users = page.get_by_test_id("cost-user-row")
        await expect(users).to_have_count(2)
        for name in ("alice", "bob"):
            row = page.locator(f'[data-testid="cost-user-row"][data-user="{name}"]')
            await expect(row).to_contain_text("local, no charge")
            await expect(row.locator("td").nth(1)).to_have_text("1")
        await expect(page.get_by_test_id("costs-by-user")).not_to_contain_text("own task")
        await expect(page.locator('[data-testid="cost-thread"] option')).to_have_count(1)
        await page.get_by_test_id("costs-by-user").scroll_into_view_if_needed()
        await view.shot("phase13", "costs-by-user")


async def test_p13_d07_a_key_is_made_scoped_shown_once_and_revoked_on_the_keys_page(tmp_path):
    async with remote_ui(tmp_path, two_runs()) as view:
        page = view.page
        await sign_in(view, "bob")
        await page.get_by_test_id("nav-keys").click()
        await expect(page.get_by_test_id("keys-empty")).to_be_visible()
        # Bob is no admin: the admin scope is not offered to him.
        await expect(page.get_by_test_id("key-scope-admin")).to_have_count(0)
        await expect(page.get_by_test_id("key-admin-note")).to_be_visible()
        # A key needs a name and a scope.
        await page.get_by_test_id("key-create").click()
        await expect(page.get_by_test_id("key-form-error")).to_contain_text("name")
        await page.get_by_test_id("key-name").fill("nightly build")
        await page.get_by_test_id("key-scope-read").uncheck()
        await page.get_by_test_id("key-create").click()
        await expect(page.get_by_test_id("key-form-error")).to_contain_text("scope")
        await page.get_by_test_id("key-scope-read").check()
        await page.get_by_test_id("key-scope-run").check()
        await page.get_by_test_id("key-create").click()
        # Its value is on screen now, with the warning that this is the only time.
        created = page.get_by_test_id("key-created")
        await expect(created).to_contain_text("it is not shown again")
        value = (await page.get_by_test_id("key-value").inner_text()).strip()
        assert value.startswith("agk_") and len(value) > 50
        row = page.get_by_test_id("key-row")
        await expect(row).to_have_count(1)
        await expect(row.get_by_test_id("key-scopes")).to_have_text("read, run")
        await expect(row.get_by_test_id("key-status")).to_have_text("active")
        await view.shot("phase13", "api-key-created")
        # The key works, as bob, with its scopes.
        program = Caller(view.base, key=value)
        try:
            assert (await program.get("/session")).json()["user"] == "bob"
            started = await program.post("/threads", {"task": "started by the nightly build", "safety": "sandboxed"})
            assert started.status_code == 200
            thread_id = started.json()["thread_id"]
            await wait_done(view, thread_id)
            assert (await program.post(f"/threads/{thread_id}/approve", {"decisions": {}})).status_code == 403

            # Leave the page and come back: the value is gone, and no request brings it back.
            secret = value[17:]
            await page.reload()
            await expect(page.get_by_test_id("key-row")).to_have_count(1)
            await expect(page.get_by_test_id("key-created")).to_have_count(0)
            await expect(page.get_by_test_id("key-value")).to_have_count(0)
            assert secret not in await page.content()
            listed = await page.evaluate("fetch('/api/v1/keys').then(r => r.text())")
            assert secret not in listed and "nightly build" in listed
            await expect(page.get_by_test_id("key-row")).not_to_contain_text("never")  # it has been used
            await view.shot("phase13", "api-keys")

            # The costs page counts the run under the key that started it.
            await page.goto(f"{view.base}/costs")
            keyed = page.locator('[data-testid="cost-key-row"]').nth(0)
            await expect(keyed).to_contain_text("nightly build")
            await expect(keyed.locator("td").nth(1)).to_have_text("1")
            await expect(keyed.get_by_test_id("cost-key-text")).to_have_text("local, no charge")
            browser_row = page.locator('[data-testid="cost-key-row"][data-key=""]')
            await expect(browser_row).to_contain_text("Signed in (no key)")
            await expect(browser_row.locator("td").nth(1)).to_have_text("0")
            await page.get_by_test_id("costs-by-key").scroll_into_view_if_needed()
            await view.shot("phase13", "costs-by-key")

            # Revoke: asked first, then the key stops working at once and stays listed as revoked.
            await page.goto(f"{view.base}/keys")
            await page.get_by_test_id("key-revoke").click()
            await expect(page.get_by_test_id("revoke-confirm")).to_be_visible()
            await page.get_by_test_id("revoke-cancel").click()
            assert (await program.get("/threads")).status_code == 200
            await page.get_by_test_id("key-revoke").click()
            await page.get_by_test_id("revoke-yes").click()
            await expect(page.get_by_test_id("key-row")).to_have_attribute("data-revoked", "yes")
            await expect(page.get_by_test_id("key-status")).to_contain_text("revoked")
            await expect(page.get_by_test_id("key-revoke")).to_have_count(0)
            assert (await program.get("/threads")).status_code == 401
            await view.shot("phase13", "api-key-revoked")
        finally:
            await program.close()
        # An admin is offered the admin scope.
        await page.get_by_test_id("sign-out").click()
        await sign_in(view, "alice")
        await page.goto(f"{view.base}/keys")
        await expect(page.get_by_test_id("keys-empty")).to_be_visible()  # bob's key is not hers to see
        await expect(page.get_by_test_id("key-scope-admin")).to_be_visible()


async def test_p13_d12_the_local_ui_has_no_sign_in_and_works_as_before(tmp_path):
    async with ui(tmp_path, Script(text("a plan"), text("done"))) as view:
        page = view.page
        # Signed in by the start link, as ever. No user chip, no sign-out, no table of users.
        await expect(page.get_by_test_id("status-bar")).to_be_visible()
        await expect(page.get_by_test_id("signed-in-user")).to_have_count(0)
        await expect(page.get_by_test_id("sign-out")).to_have_count(0)
        thread_id = await view.start_run("a local task")
        await view.wait_status(thread_id, "done")
        await expect(page.locator(ITEM)).to_have_count(1)
        # The page talks to the versioned API.
        async with page.expect_response(lambda r: "/api/v1/threads" in r.url) as seen:
            await asyncio.sleep(0)
        assert (await seen.value).status == 200
        await page.goto(f"{view.base}/costs")
        await expect(page.get_by_test_id("costs-by-key")).to_be_visible()
        await expect(page.get_by_test_id("costs-by-user")).to_have_count(0)
        # API keys can be made for local programs too.
        await page.get_by_test_id("nav-keys").click()
        await page.get_by_test_id("key-name").fill("local script")
        await page.get_by_test_id("key-create").click()
        await expect(page.get_by_test_id("key-value")).to_contain_text("agk_")
        await expect(page.get_by_test_id("key-row")).to_have_count(1)
        # A browser that is not signed in gets the start-link message, not a password form.
        other = await view.context.browser.new_context()
        try:
            stranger = await other.new_page()
            await stranger.goto(view.base + "/")
            await expect(stranger.get_by_test_id("signed-out")).to_contain_text("start link")
            await expect(stranger.get_by_test_id("login-form")).to_have_count(0)
        finally:
            await other.close()
