"""The inspector, the full log, and timeline filters."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

from playwright.async_api import expect
from pydantic_ai import RunContext, Tool
from pydantic_ai.messages import ModelMessagesTypeAdapter

from app.config import Endpoint
from app.llm_factory import build_endpoint_model
from app.tools.files import ToolDeps, finish_output, wrap_untrusted
from tests.conftest import FakeOpenAI, Script, call, make_settings, text
from tests.ui.kit import ui

EVENT = '[data-testid="event"]'
SEARCH = 'input[data-testid="filter-text"]'


async def get(view, path: str) -> Any:
    return await view.page.evaluate("async (path) => (await fetch(path)).json()", path)


async def shown_ids(page) -> list[int]:
    return [int(i) for i in await page.locator(EVENT).evaluate_all("els => els.map(e => e.dataset.id)")]


async def test_p04_d01_model_call_shows_exact_messages_raw_response_and_call_facts(tmp_path):
    script = Script(call("write_file", path="a.txt", content="hello\n"), text("all done"))
    async with ui(tmp_path, script) as view:
        page = view.page
        thread_id = await view.start_run("write the greeting file")
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        await expect(page.get_by_test_id("inspector-placeholder")).to_be_visible()

        events = await view.h.events(thread_id)
        calls = [e for e in events if e.type == "model_call"]
        assert [e.data["role"] for e in calls] == ["planner", "executor", "executor"]
        second = calls[1]  # the executor's first call: it answered with a tool call

        await page.locator(f'{EVENT}[data-id="{second.id}"]').click()
        inspector = page.get_by_test_id("inspector-event")
        await expect(inspector).to_have_attribute("data-type", "model_call")
        await expect(page.get_by_test_id("call-model")).to_have_text("test-model")
        await expect(page.get_by_test_id("call-host")).to_have_text("127.0.0.1")
        await expect(page.get_by_test_id("call-tokens")).to_have_text(
            f"{second.data['tokens_in']} in / {second.data['tokens_out']} out")
        await expect(page.get_by_test_id("call-cost")).to_have_text("local, no charge")
        await expect(page.get_by_test_id("call-duration")).to_have_text(f"{second.data['duration']:.2f} s")
        assert second.data["duration"] >= 0

        # What is stored is exactly what the model was sent.
        sent = ModelMessagesTypeAdapter.dump_python(script.requests[1][1], mode="json")
        stored = await get(view, f"/api/threads/{thread_id}/calls/{second.data['call']}")
        assert stored["request"]["messages"] == sent
        assert stored["request"]["model"] == "test-model" and stored["request"]["host"] == "127.0.0.1"
        assert "write_file" in [tool["name"] for tool in stored["request"]["tools"]]
        assert stored["response"]["parts"][0]["tool_name"] == "write_file"
        assert json.loads(stored["response"]["parts"][0]["args"]) == {"path": "a.txt", "content": "hello\n"}

        # And the inspector shows it.
        await expect(page.get_by_test_id("sent-message")).to_have_count(len(sent))
        await expect(page.get_by_test_id("sent-message").first).to_contain_text("write the greeting file")
        await expect(page.get_by_test_id("sent-tools")).to_contain_text("write_file")
        raw = page.get_by_test_id("raw-response")
        await expect(raw).to_contain_text('"tool_name": "write_file"')
        await expect(raw).to_contain_text("a.txt")
        shown = json.loads(await raw.inner_text())
        assert shown == stored["response"]

        # The last call got the tool's result in its messages and answered in text.
        await page.locator(f'{EVENT}[data-id="{calls[2].id}"]').click()
        await expect(page.locator('[data-testid="sent-part"][data-kind="tool-return"]')).to_have_count(1)
        await expect(page.get_by_test_id("raw-response")).to_contain_text("all done")
        await expect(page).to_have_url(re.compile(rf"event={calls[2].id}"))


SECRET = "sk-test-9f8e7d6c5b4a-do-not-store"


class FailsThird(FakeOpenAI):
    """The planner and the first executor call work; the next request is refused, echoing the key."""

    requests: list[dict] = []

    def do_POST(self):
        if len(type(self).requests) >= 2:
            self.rfile.read(int(self.headers["Content-Length"]))
            type(self).requests.append({"auth": self.headers.get("Authorization")})
            self._send(401, {"error": {
                "message": f"Incorrect API key provided: {SECRET}. Request headers: "
                           f"Authorization: Bearer {SECRET}",
                "type": "invalid_request_error", "code": "invalid_api_key"}})
            return
        super().do_POST()


async def test_p04_d02_no_payload_holds_an_api_key_or_authorization_header_even_for_a_failed_request(tmp_path):
    FailsThird.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FailsThird)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        endpoint = Endpoint(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", model="some-local-model",
                            api_key=SECRET, context_window=8192)
        settings = make_settings(tmp_path, endpoint, safety="sandboxed")
        real = SimpleNamespace(model=build_endpoint_model(endpoint))
        async with ui(tmp_path, real, settings=settings) as view:
            page = view.page
            thread_id = await view.start_run("write a greeting")
            await view.wait_status(thread_id, "failed")
            # The key really was in use on every request.
            assert [r["auth"] for r in FailsThird.requests] == [f"Bearer {SECRET}"] * 3

            events = await view.h.events(thread_id)
            failed = [e for e in events if e.type == "model_error"]
            good = [e for e in events if e.type == "model_call"]
            assert len(failed) == 1 and len(good) == 2
            assert "[removed]" in failed[0].data["error"]

            # Everything the server will hand out about this thread.
            served = [
                await get(view, f"/api/threads/{thread_id}"),
                await get(view, f"/api/threads/{thread_id}/events"),
                await get(view, "/api/threads"),
                *[await get(view, f"/api/threads/{thread_id}/calls/{e.data['call']}") for e in good + failed],
            ]
            failed_payload = served[-1]
            assert failed_payload["response"] is None and "[removed]" in failed_payload["error"]
            assert failed_payload["request"]["messages"]  # what was sent is still there
            for body in served:
                dumped = json.dumps(body)
                assert SECRET not in dumped
                assert not re.search(r"(?i)bearer\s+(?!\[removed\])\S", dumped), dumped[:400]

            # And everything on disk.
            db = sqlite3.connect(settings.data_dir / "agent.sqlite")
            try:
                rows = db.execute("SELECT request, response, error FROM payloads").fetchall()
                assert len(rows) == 3
                stored = json.dumps(rows) + json.dumps(db.execute("SELECT data FROM events").fetchall())
            finally:
                db.close()
            assert SECRET not in stored and not re.search(r"(?i)authorization[\"']?\s*[:=]\s*(?!\[removed\])\S", stored)

            # The inspector shows the failed request without the key.
            await view.open_thread(thread_id)
            await page.locator(f'{EVENT}[data-type="model_error"]').click()
            await expect(page.get_by_test_id("call-error")).to_contain_text("[removed]")
            await expect(page.get_by_test_id("sent-message").first).to_be_visible()
            await expect(page.get_by_test_id("raw-response")).to_have_count(0)
            assert SECRET not in await page.content()
    finally:
        server.shutdown()
        server.server_close()


HOSTILE = '<img src=x onerror="window.__pwned = 1"><script>window.__pwned = 2</script><b id="planted">bold</b>'


async def fetch_page(ctx: RunContext[ToolDeps], url: str) -> str:
    """Test-only tool that returns a page from an untrusted source."""
    await ctx.deps.emit("tool_call", {"tool": "fetch_page", "args": {"url": url}})
    await ctx.deps.mark_untrusted("web", url)
    return await finish_output(ctx.deps, "fetch_page", wrap_untrusted(HOSTILE, url))


async def test_p04_d03_untrusted_content_is_rendered_as_text_with_an_untrusted_badge(tmp_path):
    script = Script(call("fetch_page", url="http://example.test/page"), text("read it"))
    extras = dict(extra_tools=[Tool(fetch_page)], extra_tool_kinds={"fetch_page": "read"})
    async with ui(tmp_path, script, runtime_kwargs=extras) as view:
        page = view.page
        thread_id = await view.start_run("read the page")
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        events = await view.h.events(thread_id)
        last_call = [e for e in events if e.type == "model_call"][-1]

        # The model call that was sent the page.
        await page.locator(f'{EVENT}[data-id="{last_call.id}"]').click()
        returned = page.locator('[data-testid="sent-part"][data-kind="tool-return"]')
        await expect(returned).to_have_count(1)
        await expect(returned.get_by_test_id("untrusted-badge")).to_have_text("untrusted")
        await expect(returned.locator("pre")).to_contain_text('<img src=x onerror="window.__pwned = 1">')
        await expect(returned.locator("pre")).to_contain_text("<untrusted_source")
        # Parts that are not from an untrusted source carry no badge.
        trusted = page.locator('[data-testid="sent-part"][data-untrusted="false"]')
        assert await trusted.count() >= 1
        await expect(trusted.first.get_by_test_id("untrusted-badge")).to_have_count(0)

        # The tool result itself.
        await page.locator(f'{EVENT}[data-type="tool_result"]').click()
        await expect(page.get_by_test_id("untrusted-badge")).to_be_visible()
        await expect(page.get_by_test_id("tool-result")).to_contain_text("<script>window.__pwned = 2</script>")

        # Nothing from it became markup, and nothing ran.
        for scope in ("inspector", "timeline"):
            assert await page.get_by_test_id(scope).locator("img, script, #planted").count() == 0
        assert await page.evaluate("() => window.__pwned") is None


async def test_p04_d04_truncated_tool_result_links_to_the_full_log_and_opens_it(tmp_path):
    body = "".join(f"line {n}\n" for n in range(400)) + "THE-VERY-LAST-LINE\n"
    script = Script(call("write_file", path="big.txt", content=body), call("read_file", path="big.txt"),
                    text("read it"))
    async with ui(tmp_path, script, limits={"tool_output_limit": 300}) as view:
        page = view.page
        thread_id = await view.start_run("read the big file")
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        result = next(e for e in await view.h.events(thread_id)
                      if e.type == "tool_result" and e.data["tool"] == "read_file")
        assert result.data["log"] and result.data["chars"] > 300

        await page.locator(f'{EVENT}[data-id="{result.id}"]').click()
        await expect(page.get_by_test_id("tool-args")).to_contain_text("big.txt")
        await expect(page.get_by_test_id("tool-result")).not_to_contain_text("THE-VERY-LAST-LINE")
        await page.get_by_test_id("open-log").click()
        log = page.get_by_test_id("log-text")
        await expect(log).to_contain_text("THE-VERY-LAST-LINE")
        on_disk = (view.h.runtime.paths(thread_id).logs / result.data["log"]).read_text(encoding="utf-8")
        assert (await log.inner_text()).strip() == on_disk.strip()

        # A result that was not truncated has no log link.
        small = next(e for e in await view.h.events(thread_id)
                     if e.type == "tool_result" and e.data["tool"] == "write_file")
        await page.keyboard.press("Escape")
        await expect(page.get_by_test_id("log-dialog")).to_have_count(0)
        await page.locator(f'{EVENT}[data-id="{small.id}"]').click()
        await expect(page.get_by_test_id("tool-result")).to_be_visible()
        await expect(page.get_by_test_id("open-log")).to_have_count(0)

        # A name that is not a log of this thread is refused.
        status = await page.evaluate(
            "async (p) => (await fetch(p)).status", f"/api/threads/{thread_id}/logs/..%2F..%2Fagent.sqlite")
        assert status == 404


def by_node(events) -> dict[int, str]:
    node, out = "", {}
    for event in events:
        if event.type == "node":
            node = event.data["name"]
        out[event.id] = node
    return out


async def test_p04_d05_timeline_filters_by_type_node_and_text_live_in_the_url_and_survive_reload(tmp_path):
    script = Script(call("write_file", path="needle.txt", content="x\n"), text("done"))
    async with ui(tmp_path, script) as view:
        page = view.page
        thread_id = await view.start_run()
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        events = await view.h.events(thread_id)
        everything = [e.id for e in events]
        nodes = by_node(events)
        await expect(page.locator(EVENT)).to_have_count(len(everything))

        def query() -> dict[str, list[str]]:
            return parse_qs(urlparse(page.url).query)

        # By event type.
        await page.get_by_test_id("filter-type").click()
        await page.locator(".q-menu .q-item").filter(has_text=re.compile(r"^tool_call$")).click()
        want = [e.id for e in events if e.type == "tool_call"]
        await expect(page.locator(EVENT)).to_have_count(len(want))
        assert await shown_ids(page) == want and query()["type"] == ["tool_call"]
        await expect(page.get_by_test_id("filter-count")).to_have_text(f"{len(want)} of {len(everything)}")
        await page.reload()
        await expect(page.locator(EVENT)).to_have_count(len(want))
        assert await shown_ids(page) == want and query()["type"] == ["tool_call"]

        # By node, added to the type filter.
        await page.get_by_test_id("filter-node").click()
        await page.locator(".q-menu .q-item").filter(has_text=re.compile(r"^Execute$")).click()
        want = [e.id for e in events if e.type == "tool_call" and nodes[e.id] == "Execute"]
        await expect(page.locator(EVENT)).to_have_count(len(want))
        assert query()["node"] == ["Execute"] and query()["type"] == ["tool_call"]

        # By node alone, from the URL.
        await page.goto(f"{view.base}/threads/{thread_id}?node=Execute")
        want = [e.id for e in events if nodes[e.id] == "Execute"]
        assert 0 < len(want) < len(everything)
        await expect(page.locator(EVENT)).to_have_count(len(want))
        assert await shown_ids(page) == want

        # Free text.
        await page.goto(f"{view.base}/threads/{thread_id}")
        await page.locator(SEARCH).fill("needle.txt")
        want = [e.id for e in events if "needle.txt" in json.dumps(e.data)]
        assert 0 < len(want) < len(everything)
        await expect(page.locator(EVENT)).to_have_count(len(want))
        await expect(page).to_have_url(re.compile(r"q=needle\.txt"))
        assert await shown_ids(page) == want
        await page.reload()
        await expect(page.locator(SEARCH)).to_have_value("needle.txt")
        await expect(page.locator(EVENT)).to_have_count(len(want))
        assert await shown_ids(page) == want

        # Nothing matches: the timeline says so.
        await page.locator(SEARCH).fill("no-such-text-anywhere")
        await expect(page.get_by_test_id("timeline-no-match")).to_be_visible()

        # Clicking a node in the graph filters the timeline to that node.
        await page.goto(f"{view.base}/threads/{thread_id}?tab=graph")
        await page.locator('[data-testid="graph-svg"] .gnode[data-node="Plan"]').click()
        await expect(page.get_by_test_id("timeline")).to_be_visible()
        want = [e.id for e in events if nodes[e.id] == "Plan"]
        await expect(page.locator(EVENT)).to_have_count(len(want))
        assert await shown_ids(page) == want and query() == {"node": ["Plan"]}

        # Collapsing a node hides the events under it.
        await page.goto(f"{view.base}/threads/{thread_id}")
        await expect(page.locator(EVENT)).to_have_count(len(everything))
        await page.get_by_test_id("collapse-all").click()
        kept = [e.id for e in events if e.type == "node" or not nodes[e.id]]
        await expect(page.locator(EVENT)).to_have_count(len(kept))
