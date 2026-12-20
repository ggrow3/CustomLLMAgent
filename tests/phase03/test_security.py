"""Local authentication, request guards, safe rendering, reconnection."""

from __future__ import annotations

import asyncio
import http.client
import json
from typing import Any

import pytest
from playwright.async_api import expect

from app.config import Endpoint
from app.main import build_parser
from app.server import BindRefused, build_server, check_bind
from tests.conftest import Script, call, make_settings, text
from tests.phase03.test_run import gated
from tests.ui.kit import browser_page, ui


def raw(port: int, method: str, path: str, headers: dict[str, str] | None = None, body: Any = None,
        host: str | None = None, read: bool = True) -> tuple[int, dict[str, str], str]:
    """One HTTP request with exactly the headers given (no browser, no defaults)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", host or f"127.0.0.1:{port}")
        data = json.dumps(body).encode() if body is not None else b""
        if body is not None:
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            conn.putheader(name, value)
        conn.endheaders(data)
        response = conn.getresponse()
        return response.status, {k.lower(): v for k, v in response.getheaders()}, (
            response.read().decode("utf-8", "replace") if read else "")
    finally:
        conn.close()


async def araw(*args: Any, **kwargs: Any):
    return await asyncio.to_thread(raw, *args, **kwargs)


async def credentials(view) -> tuple[str, str]:
    """The signed-in browser's session cookie and CSRF token."""
    cookies = {c["name"]: c for c in await view.context.cookies()}
    session = cookies["agent_session"]
    assert session["httpOnly"] is True and session["sameSite"] == "Strict"
    csrf = (await view.page.evaluate("async () => (await (await fetch('/api/session')).json()).csrf"))
    return f"agent_session={session['value']}", csrf


async def test_p03_d15_state_changing_request_without_cookie_and_csrf_header_is_rejected(tmp_path):
    async with ui(tmp_path, Script(text("done"))) as view:
        port = view.port
        cookie, csrf = await credentials(view)
        origin = f"http://127.0.0.1:{port}"
        body = {"task": "should not start"}
        attempts = {
            "no cookie, no token": ({"Origin": origin}, 401, "session"),
            "token without a cookie": ({"Origin": origin, "X-CSRF-Token": csrf}, 401, "session"),
            "an invented cookie": ({"Origin": origin, "Cookie": "agent_session=made-up", "X-CSRF-Token": csrf}, 401, "session"),
            "cookie without the token": ({"Origin": origin, "Cookie": cookie}, 403, "csrf"),
            "cookie with a wrong token": ({"Origin": origin, "Cookie": cookie, "X-CSRF-Token": "wrong"}, 403, "csrf"),
            "cookie and token, no Origin": ({"Cookie": cookie, "X-CSRF-Token": csrf}, 403, "origin"),
        }
        for name, (headers, status, guard) in attempts.items():
            got = await araw(port, "POST", "/api/threads", headers, body)
            assert (got[0], json.loads(got[2])["guard"]) == (status, guard), name
        # Every state-changing endpoint is behind the same check.
        for method, path in (("POST", "/api/threads/x/stop"), ("POST", "/api/threads/x/pause"),
                             ("POST", "/api/threads/x/resume"), ("POST", "/api/threads/x/approve"),
                             ("POST", "/api/threads/x/limits"), ("PUT", "/api/settings"),
                             ("POST", "/api/settings/test")):
            assert (await araw(port, method, path, {"Origin": origin, "Cookie": cookie}, {}))[0] == 403, path
            assert (await araw(port, method, path, {"Origin": origin}, {}))[0] == 401, path
        # Reading needs the session as well.
        for path in ("/api/threads", "/api/settings", "/api/health", "/api/graph", "/api/session"):
            assert (await araw(port, "GET", path))[0] == 401, path
        assert await view.h.runtime.threads.all(view.h.settings.user_id) == []  # nothing got through

        # With all three, the same request is accepted.
        ok = await araw(port, "POST", "/api/threads", {"Origin": origin, "Cookie": cookie, "X-CSRF-Token": csrf},
                        {"task": "allowed", "safety": "sandboxed"})
        assert ok[0] == 200
        await view.wait_status(json.loads(ok[2])["thread_id"], "done")


async def test_p03_d16_foreign_origin_or_host_is_rejected(tmp_path):
    async with ui(tmp_path, Script(text("done"), text("done"))) as view:
        port = view.port
        cookie, csrf = await credentials(view)
        good = {"Cookie": cookie, "X-CSRF-Token": csrf}
        body = {"task": "should not start", "safety": "sandboxed"}

        for origin in ("http://evil.example", f"http://evil.example:{port}", f"https://127.0.0.1:{port}",
                       f"http://127.0.0.1:{port + 1}", f"http://127.0.0.1.evil.example:{port}", "null"):
            got = await araw(port, "POST", "/api/threads", {**good, "Origin": origin}, body)
            assert (got[0], json.loads(got[2])["guard"]) == (403, "origin"), origin
            # A foreign origin may not read either.
            assert (await araw(port, "GET", "/api/threads", {"Cookie": cookie, "Origin": origin}))[0] == 403

        # DNS rebinding: the browser reaches 127.0.0.1 but says another Host.
        for host in ("evil.example", f"evil.example:{port}", f"127.0.0.1.evil.example:{port}", "127.0.0.1",
                     f"127.0.0.1:{port + 1}", f"localhost.evil.example:{port}", f"[::1]:{port}"):
            for method, path in (("GET", "/"), ("GET", "/api/threads"), ("POST", "/api/threads")):
                headers = {**good, "Origin": f"http://127.0.0.1:{port}"} if method == "POST" else {"Cookie": cookie}
                got = await araw(port, method, path, headers, body if method == "POST" else None, host=host)
                assert (got[0], json.loads(got[2])["guard"]) == (403, "host"), (host, path)
        assert await view.h.runtime.threads.all(view.h.settings.user_id) == []

        # Both local names are accepted, each with its own matching origin.
        for host in (f"127.0.0.1:{port}", f"localhost:{port}"):
            assert (await araw(port, "GET", "/api/threads", {"Cookie": cookie}, host=host))[0] == 200
            ok = await araw(port, "POST", "/api/threads", {**good, "Origin": f"http://{host}"}, body, host=host)
            assert ok[0] == 200, host
            await view.wait_status(json.loads(ok[2])["thread_id"], "done", "failed")


async def test_p03_d17_server_refuses_to_bind_to_anything_but_127_0_0_1(tmp_path):
    async with ui(tmp_path) as view:
        for host in ("0.0.0.0", "::", "localhost", "192.168.1.10", ""):
            with pytest.raises(BindRefused):
                check_bind(host)
            with pytest.raises(BindRefused):
                build_server(view.h.runtime, view.h.graph, host=host, port=view.port + 1)
        # The running server listens on the loopback address only.
        addresses = [sock.getsockname()[0] for server in view.served.server.servers for sock in server.sockets]
        assert addresses == ["127.0.0.1"]
    # And the command line has no way to ask for another address.
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--ui", "--host", "0.0.0.0"])
    assert build_parser().parse_args(["--ui"]).ui is True


async def test_p03_d18_untrusted_content_with_script_tags_is_rendered_as_text_and_not_executed(tmp_path):
    payload = '<script>window.__pwned = 1</script><img src=x onerror="window.__pwned = 2">'
    script = Script(
        call("write_file", path="page.html", content=payload),
        call("read_file", path="page.html"),
        text("The page says: " + payload),
    )
    async with ui(tmp_path, script) as view:
        page = view.page
        thread_id = await view.start_run("summarise " + payload)
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        await expect(page.locator('[data-testid="event"][data-type="run_end"]')).to_be_visible()

        # The payload is on the page as text: in the task, the tool arguments,
        # the tool result, the model's text and the thread list.
        timeline = await page.get_by_test_id("timeline").inner_text()
        assert timeline.count("<script>window.__pwned = 1</script>") >= 3
        await expect(page.get_by_test_id("thread-task")).to_have_text("summarise " + payload)
        await expect(page.get_by_test_id("thread-item")).to_contain_text("<script>window.__pwned = 1</script>")
        # None of it became markup, and none of it ran.
        assert await page.locator("main script, main img, nav script, nav img, header script").count() == 0
        assert await page.evaluate("() => window.__pwned") is None

        # The same while it streams in.
        gate = asyncio.Event()
        script.executor.append(gated(gate, [payload], [" end"]))
        live = await view.start_run("stream it")
        await view.open_thread(live)
        await expect(page.get_by_test_id("live-text")).to_contain_text("<script>window.__pwned = 1</script>")
        assert await page.locator("main script, main img").count() == 0
        gate.set()
        await view.wait_status(live, "done")
        await page.get_by_test_id("tab-graph").click()
        await expect(page.locator('[data-testid="graph-svg"] g.node').first).to_be_visible()
        assert await page.evaluate("() => window.__pwned") is None

        # Defence in depth: the page may only run scripts from this server.
        response = await page.request.get(view.base + "/")
        policy = response.headers["content-security-policy"]
        assert "script-src 'self'" in policy and "unsafe-eval" not in policy
        assert "'unsafe-inline'" not in policy.split("script-src")[1].split(";")[0]
        assert response.headers["x-content-type-options"] == "nosniff"


async def test_p03_d19_no_response_contains_the_api_key_value(tmp_path):
    key = "sk-test-SECRET-do-not-leak-0123456789"
    endpoint = Endpoint("http://localhost:11434/v1", "keyed-model", key, 8192, None, None)
    settings = make_settings(tmp_path, endpoint=endpoint, safety="sandboxed")
    script = Script(call("write_file", path="a.txt", content="x\n"), text("done"), text("ok"), text("ok"))
    async with ui(tmp_path, script, settings=settings) as view:
        page = view.page
        seen: list[tuple[str, str]] = []
        pending: list[asyncio.Task[Any]] = []

        async def capture(response):
            try:
                body = (await response.body()).decode("utf-8", "replace")
            except Exception:  # noqa: BLE001 - a stream or a redirect has no body to read
                body = ""
            seen.append((response.url, json.dumps(await response.all_headers()) + body))

        page.on("response", lambda r: pending.append(asyncio.ensure_future(capture(r))))

        thread_id = await view.start_run()
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        await page.get_by_test_id("tab-graph").click()
        await page.get_by_test_id("nav-health").click()
        await expect(page.get_by_test_id("health-row").first).to_be_visible()
        await page.get_by_test_id("new-run").click()
        await expect(page.get_by_test_id("start-run")).to_be_visible()
        await page.get_by_test_id("nav-settings").click()
        await expect(page.get_by_test_id("settings-key")).to_contain_text("Key present")
        await page.get_by_test_id("settings-save").click()
        await expect(page.get_by_test_id("settings-saved")).to_be_visible()
        await page.get_by_test_id("settings-test").click()
        await expect(page.get_by_test_id("probe-result")).to_be_visible()
        await asyncio.gather(*pending)

        # Every endpoint, asked directly, including errors and the event stream.
        cookies = {c["name"]: c["value"] for c in await view.context.cookies()}
        cookie = {"Cookie": f"agent_session={cookies['agent_session']}"}
        for path in ("/api/session", "/api/threads", f"/api/threads/{thread_id}", f"/api/threads/{thread_id}/events",
                     "/api/graph", "/api/options", "/api/health", "/api/settings", "/api/threads/nope", "/api/nope",
                     "/", "/settings"):
            status, headers, body = await araw(view.port, "GET", path, cookie)
            seen.append((path, json.dumps(headers) + body))
        stream = await asyncio.to_thread(read_stream, view.port, f"/api/threads/{thread_id}/stream", cookie)
        seen.append(("stream", "\n".join(stream)))

        assert len(seen) > 25 and any("/api/settings" in url for url, _ in seen)
        leaks = [url for url, content in seen if key in content or key[:16] in content]
        assert leaks == []
        assert key not in await page.content()
        settings_body = json.loads(next(c for u, c in seen if u == "/api/settings").split("}", 1)[1])
        assert settings_body["key_present"] is True and "api_key" not in settings_body
        # It is not written to the override file or the event log either.
        assert key not in (settings.data_dir / "settings.local.json").read_text(encoding="utf-8")
        assert all(key not in json.dumps(e.data) for e in await view.h.events(thread_id))

        # The key cannot be set through the API.
        changed = await view.post("/api/settings", {"api_key": "other", "model": "keyed-model"}, method="PUT")
        assert changed["status"] == 200 and view.h.runtime.settings.endpoint.api_key == key


def read_stream(port: int, path: str, headers: dict[str, str]) -> list[str]:
    """Read a server-sent event stream up to the point where the replay is done."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path, headers=headers)
        response = conn.getresponse()
        assert response.status == 200 and response.getheader("content-type").startswith("text/event-stream")
        lines: list[str] = []
        while True:
            line = response.readline().decode("utf-8").rstrip("\r\n")
            if line == ": ready":
                return lines
            lines.append(line)
    finally:
        conn.close()


def ids(lines: list[str]) -> list[int]:
    return [int(line[4:]) for line in lines if line.startswith("id: ")]


async def test_p03_d20_sse_reconnect_resumes_from_the_last_event_id_with_no_loss_or_duplicates(tmp_path):
    gate = asyncio.Event()
    script = Script(gated(gate, ["before "], [" after"]), )
    async with ui(tmp_path, script) as view:
        page = view.page
        thread_id = await view.start_run()
        await view.open_thread(thread_id)
        await expect(page.get_by_test_id("live-text")).to_contain_text("before")
        shown = page.locator('[data-testid="event"]')
        before = [e.id for e in await view.h.events(thread_id)]
        await expect(shown).to_have_count(len(before))
        await expect(page.get_by_test_id("connection-banner")).to_have_count(0)

        # The server goes away. The run itself keeps going in this process.
        await view.stop_server()
        with pytest.raises(OSError):
            await araw(view.port, "GET", "/")  # nothing is listening any more
        await expect(page.get_by_test_id("connection-banner")).to_be_visible()
        await expect(page.get_by_test_id("connection-banner")).to_contain_text("Reconnecting")

        gate.set()  # events are produced while the browser is disconnected
        await view.wait_status(thread_id, "done")
        everything = [e.id for e in await view.h.events(thread_id)]
        missed = [i for i in everything if i not in before]
        assert len(missed) >= 3 and everything == sorted(everything)
        await expect(shown).to_have_count(len(before))  # the page has not seen them

        # The server comes back on the same port; the page reconnects by itself.
        await view.start_server()
        if True:
            await expect(page.get_by_test_id("connection-banner")).to_have_count(0, timeout=15_000)
            await expect(shown).to_have_count(len(everything))
            on_page = [int(v) for v in await shown.evaluate_all("els => els.map(e => e.dataset.id)")]
            assert on_page == everything  # nothing lost, nothing repeated, in order
            await expect(page.get_by_test_id("run-status")).to_have_text("finished")

            # The protocol itself: a reconnect names the last id and gets only what follows.
            cookies = {c["name"]: c["value"] for c in await view.context.cookies()}
            cookie = {"Cookie": f"agent_session={cookies['agent_session']}"}
            path = f"/api/threads/{thread_id}/stream"
            assert ids(await asyncio.to_thread(read_stream, view.port, path, cookie)) == everything
            last = before[-1]
            resumed = await asyncio.to_thread(read_stream, view.port, path, {**cookie, "Last-Event-ID": str(last)})
            assert ids(resumed) == missed
            assert ids(await asyncio.to_thread(read_stream, view.port, f"{path}?after={last}", cookie)) == missed
            assert ids(await asyncio.to_thread(
                read_stream, view.port, path, {**cookie, "Last-Event-ID": str(everything[-1])})) == []


async def test_p03_d21_one_time_start_url_works_once(tmp_path):
    async with ui(tmp_path, sign_in=False) as view:
        start = view.security.start_url()
        token = start.split("token=")[1]
        assert len(token) >= 32

        # Without it there is no session, and a wrong token gives none.
        assert (await araw(view.port, "GET", "/api/session"))[0] == 401
        wrong = await araw(view.port, "GET", "/auth?token=" + "x" * len(token))
        assert wrong[0] == 403 and "set-cookie" not in wrong[1]
        await view.page.goto(view.base + "/")
        await expect(view.page.get_by_test_id("signed-out")).to_contain_text("start link")

        # The first use signs this browser in.
        await view.page.goto(start)
        await expect(view.page.get_by_test_id("status-bar")).to_be_visible()
        assert "token" not in view.page.url
        assert (await view.page.evaluate("async () => (await fetch('/api/session')).status")) == 200

        # A second use, by anyone, is refused and sets no cookie.
        second = await araw(view.port, "GET", "/auth?token=" + token)
        assert second[0] == 403 and "set-cookie" not in second[1]
        assert json.loads(second[2])["guard"] == "token"
        async with browser_page() as (other, context):
            await other.goto(start)
            assert "already been used" in await other.inner_text("body")
            assert await context.cookies() == []
            await other.goto(view.base + "/")
            await expect(other.get_by_test_id("signed-out")).to_be_visible()
            assert (await other.evaluate("async () => (await fetch('/api/threads')).status")) == 401

        # The first browser's session keeps working.
        await view.page.reload()
        await expect(view.page.get_by_test_id("status-bar")).to_be_visible()
