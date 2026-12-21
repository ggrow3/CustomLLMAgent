"""Phase 11 in the browser: a failover on the timeline, an MCP tool at the approval panel,
the MCP tool list and the database indicator."""

from __future__ import annotations

import pytest
from playwright.async_api import expect

from tests.conftest import Script, call, make_settings, text
from tests.phase09.support import mix_settings, of
from tests.phase10.support import mix_ui
from tests.phase11.support import (
    CLOUD_CALL_USD, Proxy, failover_file, fresh_database, notes_server, pg_count, server_calls, with_mcp, write_mcp,
)
from tests.ui.kit import ui

EVENT = '[data-testid="event"]'
LOOKUP, PURGE = "mcp_notes_lookup", "mcp_notes_purge"
PAID = "sk-paid-phase11-secret"


def health_row(page, id_: str):
    return page.locator(f'[data-testid="health-row"][data-id="{id_}"]')


async def test_p11_d10_a_failover_shows_as_a_backend_change_on_that_call_with_the_changed_price(tmp_path):
    proxy = Proxy("local-main", "cloud-paid", "local-main")
    settings = mix_settings(tmp_path, failover_file(tmp_path), "hybrid_failover", PAID_KEY=PAID)
    async with mix_ui(settings, {}, transport=proxy.transport) as view:
        page = view.page
        thread_id = await view.start_run("write the greeting")
        await view.wait_status(thread_id, "done")
        calls = of(await view.h.events(thread_id), "model_call")
        assert [c["backend"] for c in calls] == ["local-main", "cloud-paid", "local-main"]

        await view.open_thread(thread_id)
        rows = page.locator(f'{EVENT}[data-type="model_call"]')
        await expect(rows).to_have_count(3)
        # Every model call names the backend that answered it.
        await expect(rows.nth(0)).to_have_attribute("data-backend", "local-main")
        await expect(rows.nth(0)).to_contain_text("local, no charge · answered by local-main (local-a @ 127.0.0.1)")
        assert await rows.nth(0).get_attribute("data-failover") is None
        # The failover: another backend on that call, and that backend's price.
        changed = rows.nth(1)
        await expect(changed).to_have_attribute("data-backend", "cloud-paid")
        await expect(changed).to_have_attribute("data-failover", "true")
        await expect(changed).to_contain_text(
            "$0.0060 · failover: answered by cloud-paid (cloud-b @ api.example) instead of local-main")
        await expect(rows.nth(2)).to_contain_text("local, no charge · answered by local-main")
        await expect(page.locator(f'{EVENT}[data-failover="true"]')).to_have_count(1)
        # The run's total is that one call.
        assert CLOUD_CALL_USD == pytest.approx(0.006)
        await expect(page.get_by_test_id("cost-total")).to_contain_text("$0.0060")
        await view.shot("phase11", "failover-timeline")

        await changed.click()
        backend = page.get_by_test_id("call-backend")
        await expect(backend).to_have_attribute("data-failover", "true")
        await expect(backend).to_contain_text("failover: answered by cloud-paid (cloud-b @ api.example)")
        await expect(page.get_by_test_id("call-cost")).to_have_text("$0.0060")
        await expect(page.get_by_test_id("call-model")).to_have_text("failover")
        await view.shot("phase11", "failover-call")

        await rows.nth(0).click()
        await expect(page.get_by_test_id("call-backend")).to_have_attribute("data-failover", "false")
        await expect(page.get_by_test_id("call-cost")).to_have_text("local, no charge")

        # The Costs page counts the call under the model that answered it.
        await page.goto(f"{view.base}/costs?thread={thread_id}")
        await expect(page.get_by_test_id("run-total")).to_contain_text("$0.0060")
        await expect(page.get_by_test_id("costs-page")).to_contain_text("cloud-b @ api.example")

        # Health: the proxy is asked while this mix is active.
        await page.goto(view.base + "/health")
        await expect(health_row(page, "litellm")).to_contain_text("it answers from local-main, then cloud-paid")
        await expect(health_row(page, "postgres")).to_have_count(0)  # SQLite here: no such row
        assert PAID not in await page.content()


async def test_p11_d10_an_unclassified_mcp_tool_triggers_the_approval_panel(tmp_path):
    log = tmp_path / "mcp.log"
    # `purge` is not classified in mcp.json; `lookup` is a read.
    path = write_mcp(tmp_path, {"notes": notes_server(log, ["coding"], {"lookup": "read", "add_note": "write"})})
    settings = with_mcp(make_settings(tmp_path, safety="safe"), path)
    script = Script(call(LOOKUP, topic="tides"), call(PURGE, topic="tides"), text("done"))
    async with ui(tmp_path, script, safety="safe", settings=settings) as view:
        page = view.page
        thread_id = await view.start_run("tidy the notes", safety="safe")
        await view.wait_status(thread_id, "awaiting_approval")
        # The read ran without a question; the unclassified tool waits, and has not reached the server.
        assert server_calls(log) == [{"tool": "lookup", "args": {"topic": "tides"}}]

        await view.open_thread(thread_id)
        panel = page.get_by_test_id("approval-panel")
        await expect(panel).to_be_visible()
        await expect(panel.get_by_test_id("pending-tool")).to_have_text(PURGE)
        note = panel.get_by_test_id("pending-mcp")
        await expect(note).to_have_attribute("data-classified", "false")
        await expect(note).to_contain_text("not classified in mcp.json, so it is treated as a write")
        await expect(note).to_contain_text("notes")
        await view.shot("phase11", "mcp-unclassified-approval")

        await panel.get_by_test_id("approve").click()
        await view.wait_status(thread_id, "done")
        assert [c["tool"] for c in server_calls(log)] == ["lookup", "purge"]
        # What the server returned tainted the thread, with the server as the source.
        values = (await view.h.state(thread_id)).values
        assert [(s["kind"], s["ref"]) for s in values["taint_sources"]][0] == ("mcp", "notes")


async def test_p11_d10_the_settings_page_lists_mcp_tools_with_their_classification(tmp_path):
    log = tmp_path / "mcp.log"
    path = write_mcp(tmp_path, {
        "notes": notes_server(log, ["coding", "research"], {"lookup": "read", "add_note": "write", "gone": "read"}),
        "spare": notes_server(log, [], {}),
    })
    settings = with_mcp(make_settings(tmp_path, safety="sandboxed"), path)
    async with ui(tmp_path, Script(), settings=settings) as view:
        page = view.page
        await page.goto(view.base + "/settings")
        section = page.get_by_test_id("external-tools")
        await expect(section.get_by_test_id("mcp-file")).to_have_text(str(path))
        notes = section.locator('[data-testid="mcp-server"][data-name="notes"]')
        await expect(notes).to_have_attribute("data-status", "connected")
        await expect(notes.get_by_test_id("mcp-server-modes")).to_have_text("modes: coding, research")

        def tool(name: str):
            return notes.locator(f'[data-testid="mcp-tool"][data-name="{name}"]')

        await expect(notes.get_by_test_id("mcp-tool")).to_have_count(3)
        await expect(tool("lookup").get_by_test_id("mcp-tool-kind")).to_have_text("read")
        await expect(tool("lookup").get_by_test_id("mcp-tool-modes")).to_have_text("coding, research")
        await expect(tool("add_note").get_by_test_id("mcp-tool-kind")).to_have_text("write")
        await expect(tool("add_note").get_by_test_id("mcp-tool-modes")).to_have_text("coding")  # never Research
        await expect(tool("purge")).to_have_attribute("data-classified", "false")
        await expect(tool("purge").get_by_test_id("mcp-tool-kind")).to_have_text("write")
        await expect(tool("purge").get_by_test_id("mcp-tool-unclassified")).to_have_text(
            "not classified: treated as write")
        await expect(tool("purge").get_by_test_id("mcp-tool-modes")).to_have_text("coding")
        await expect(notes.get_by_test_id("mcp-unknown-tools")).to_contain_text("gone")
        spare = section.locator('[data-testid="mcp-server"][data-name="spare"]')
        await expect(spare).to_have_attribute("data-status", "off")
        await expect(spare.get_by_test_id("mcp-tool")).to_have_count(0)

        # The database indicator: SQLite here.
        await expect(page.get_by_test_id("db-backend")).to_have_text("databasesqlite")
        await expect(section.get_by_test_id("database-backend")).to_have_text("sqlite")
        await notes.scroll_into_view_if_needed()
        await view.shot("phase11", "settings-mcp-tools")

        await page.goto(view.base + "/health")
        await expect(health_row(page, "mcp_notes")).to_contain_text("3 tool(s), enabled for coding, research")
        await expect(health_row(page, "mcp_spare")).to_have_count(0)


async def test_p11_d10_the_database_indicator_shows_postgres_and_never_its_password(tmp_path, monkeypatch):
    with fresh_database() as uri:
        monkeypatch.setenv("DB_BACKEND", "postgres")
        monkeypatch.setenv("POSTGRES_URI", uri)
        script = Script(call("write_file", path="a.txt", content="a\n"), text("done"))
        async with ui(tmp_path, script) as view:
            page = view.page
            chip = page.get_by_test_id("db-backend")
            await expect(chip).to_have_attribute("data-backend", "postgres")
            await expect(chip).to_have_text("databasepostgres")
            thread_id = await view.start_run("write the file")
            await view.wait_status(thread_id, "done")
            assert pg_count(uri, "checkpoints", "thread_id = %s", (thread_id,)) > 0

            await page.goto(view.base + "/settings")
            section = page.get_by_test_id("external-tools")
            await expect(section.get_by_test_id("database-backend")).to_have_text("postgres")
            database = uri.rsplit("/", 1)[1]
            await expect(section.get_by_test_id("database-where")).to_have_text(f"127.0.0.1:5433/{database}")
            await section.scroll_into_view_if_needed()
            await view.shot("phase11", "settings-database-postgres")

            await page.goto(view.base + "/health")
            await expect(health_row(page, "postgres")).to_contain_text("is reachable (Postgres")
            await view.shot("phase11", "health-postgres")
            session = await page.evaluate("async () => await (await fetch('/api/session')).text()")
            current = await page.evaluate("async () => await (await fetch('/api/settings')).text()")
            password = uri.split("://", 1)[1].split("@", 1)[0].split(":", 1)[1]
            for body in (session, current, await page.content()):
                assert uri not in body and f":{password}@" not in body

