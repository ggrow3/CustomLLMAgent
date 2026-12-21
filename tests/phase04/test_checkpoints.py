"""Checkpoints, rewind and fork from the UI, the Result tab, the sandbox pane, screenshots."""

from __future__ import annotations

import asyncio
import re

import pytest
from playwright.async_api import expect

from app.config import Endpoint
from app.events import format_cost
from app.timetravel import list_checkpoints
from tests.conftest import Script, call, make_settings, text
from tests.ui.kit import SHOTS, ui

EVENT = '[data-testid="event"]'
V1 = dict(path="a.txt", content="version one\n")
V2 = dict(path="a.txt", content="version two\n")
PRICED = Endpoint(base_url="https://models.example.test/v1", model="m", api_key="k-not-used",
                  context_window=100_000, price_in=3.0, price_out=15.0)


async def run_approving(view, task: str, upto: int | None = None) -> str:
    """Start a run in the safe tier and approve each gated call through the API."""
    thread_id = await view.start_run(task, safety="safe")
    await approve_until_done(view, thread_id, upto)
    return thread_id


async def approve_until_done(view, thread_id: str, upto: int | None = None) -> None:
    approved = 0
    while True:
        values = await view.wait_status(thread_id, "awaiting_approval", "done")
        if values["status"] == "done" or (upto is not None and approved >= upto):
            return
        detail = await view.page.evaluate("async (p) => (await fetch(p)).json()", f"/api/threads/{thread_id}")
        decisions = {c["tool_call_id"]: {"decision": "approve"} for c in detail["pending"]}
        result = await view.post(f"/api/threads/{thread_id}/approve", {"decisions": decisions})
        assert result["status"] == 200, result
        approved += 1
        # The gate is left before the next status is read.
        while thread_id in view.manager._waiting:
            await asyncio.sleep(0.02)


async def gates(view, thread_id: str) -> list[dict]:
    """The pauses at the approval gate, oldest first."""
    rows = await list_checkpoints(view.h.graph, thread_id)
    return [r for r in reversed(rows) if r["next"] == ["ApprovalGate"]]


def checkpoint(page, row: dict):
    return page.locator(f'[data-testid="checkpoint"][data-id="{row["checkpoint_id"]}"]')


async def test_p04_d10_checkpoint_shows_the_files_as_they_were_and_rewind_and_fork_work_from_the_ui(tmp_path):
    script = Script(call("write_file", **V1), call("write_file", **V2), text("done"), text("done again"))
    async with ui(tmp_path, script, safety="safe") as view:
        page = view.page
        thread_id = await run_approving(view, "write two versions")
        work = view.h.workspace(thread_id)
        assert (work / "a.txt").read_text(encoding="utf-8") == "version two\n"
        at_gate = await gates(view, thread_id)
        assert len(at_gate) == 2
        middle = at_gate[1]  # version one is written; version two waits for approval

        await page.goto(f"{view.base}/threads/{thread_id}?tab=checkpoints")
        rows = await list_checkpoints(view.h.graph, thread_id)
        await expect(page.get_by_test_id("checkpoint")).to_have_count(len(rows))
        await expect(page.get_by_test_id("checkpoint-none")).to_be_visible()

        # The first gate: nothing had been written yet.
        await checkpoint(page, at_gate[0]).click()
        await expect(page.get_by_test_id("checkpoint-no-files")).to_be_visible()

        # The second gate: the files as they were then, not as they are now.
        await checkpoint(page, middle).click()
        await expect(page.get_by_test_id("checkpoint-status")).to_have_text("awaiting_approval")
        files = page.get_by_test_id("checkpoint-file")
        await expect(files).to_have_count(1)
        await expect(files).to_contain_text("a.txt")
        await files.click()
        await expect(page.get_by_test_id("checkpoint-file-text")).to_have_text("version one\n", use_inner_text=False)
        await expect(page.get_by_test_id("checkpoint-detail").get_by_test_id("diff")).to_contain_text("+version one")
        await expect(page).to_have_url(re.compile(rf"checkpoint={re.escape(middle['checkpoint_id'])}"))

        # Fork: a new thread, with its own files from that point; the original is untouched.
        tree = page.get_by_test_id("fork-tree")
        await expect(tree.locator(".vue-flow__node")).to_have_count(1)
        await expect(tree.locator(".vue-flow__edge")).to_have_count(0)
        await page.get_by_test_id("fork").click()
        await expect(page.get_by_test_id("checkpoint-notice")).to_contain_text("Forked as thread")
        family = await view.page.evaluate("async (p) => (await fetch(p)).json()", f"/api/threads/{thread_id}/tree")
        forks = [t for t in family["threads"] if t["parent"] == thread_id]
        assert len(forks) == 1 and forks[0]["parent_checkpoint"] == middle["checkpoint_id"]
        fork_id = forks[0]["thread_id"]
        await expect(tree.locator(".vue-flow__node")).to_have_count(2)
        await expect(tree.locator(".vue-flow__edge")).to_have_count(1)
        await expect(tree.locator(f'.vue-flow__node[data-id="{fork_id}"]')).to_be_visible()
        await expect(page.locator('[data-testid="thread-item"]')).to_have_count(2)
        assert (view.h.workspace(fork_id) / "a.txt").read_text(encoding="utf-8") == "version one\n"
        assert (work / "a.txt").read_text(encoding="utf-8") == "version two\n"
        forked = await view.h.runtime.threads.get(fork_id)
        assert forked.safety == "safe" and forked.task == "write two versions"  # the fork keeps the guards

        # The tree leads to the fork, and the fork shows the same family.
        await tree.locator(f'.vue-flow__node[data-id="{fork_id}"]').click()
        await expect(page).to_have_url(re.compile(rf"/threads/{fork_id}"))
        await page.goto(f"{view.base}/threads/{fork_id}?tab=checkpoints")
        await expect(page.get_by_test_id("fork-tree").locator(".vue-flow__node")).to_have_count(2)

        # Rewind the original: files and state go back.
        await page.goto(f"{view.base}/threads/{thread_id}?tab=checkpoints&checkpoint={middle['checkpoint_id']}")
        await page.get_by_test_id("rewind").click()
        await expect(page.get_by_test_id("checkpoint-notice")).to_contain_text("Rewound")
        assert (work / "a.txt").read_text(encoding="utf-8") == "version one\n"
        state = await view.h.state(thread_id)
        assert state.next == ("ApprovalGate",) and state.values["snapshot_sha"] == middle["snapshot_sha"]
        assert [e.type for e in await view.h.events(thread_id)].count("rewind") == 1
        # A rewound thread waits: it goes on only when the user resumes it.
        await expect(page.get_by_test_id("run-status")).to_have_text("stopped")
        await page.get_by_test_id("resume").click()
        await view.wait_status(thread_id, "awaiting_approval")
        await expect(page.get_by_test_id("pending-args")).to_contain_text("version two")

        # The rewound run goes on from there.
        await page.get_by_test_id("approve").click()
        values = await view.wait_status(thread_id, "done")
        assert values["result"] == "done again"
        assert (work / "a.txt").read_text(encoding="utf-8") == "version two\n"
        assert (view.h.workspace(fork_id) / "a.txt").read_text(encoding="utf-8") == "version one\n"


async def test_p04_d11_checkpoints_show_cumulative_cost_and_a_rewind_does_not_reduce_total_spent(tmp_path):
    script = Script(call("write_file", **V1), call("write_file", **V2), text("done"), text("done again"))
    settings = make_settings(tmp_path, PRICED, safety="safe")
    async with ui(tmp_path, script, settings=settings) as view:
        page = view.page
        thread_id = await run_approving(view, "write two versions")
        spent = await view.h.runtime.threads.spent(thread_id)
        assert spent["priced_calls"] == 4 and spent["usd"] > 0

        await page.goto(f"{view.base}/threads/{thread_id}?tab=checkpoints")
        rows = await list_checkpoints(view.h.graph, thread_id)  # newest first
        costs = page.get_by_test_id("checkpoint-cost")
        await expect(costs).to_have_count(len(rows))
        assert await costs.all_inner_texts() == [format_cost(r["cost"]) for r in rows]
        # Cumulative: it never goes down along the run, and it ends at what was spent.
        usd = [r["cost"]["usd"] for r in reversed(rows)]
        assert usd == sorted(usd) and usd[0] == 0 and len(set(usd)) >= 4
        assert usd[-1] == pytest.approx(spent["usd"])
        total = format_cost(spent)
        await expect(page.get_by_test_id("thread-spent")).to_have_text(total)
        await expect(page.get_by_test_id("cost-total")).to_have_text(total)

        # Rewind to the second gate: the state's figure goes back, the money spent does not.
        middle = (await gates(view, thread_id))[1]
        await checkpoint(page, middle).click()
        await page.get_by_test_id("rewind").click()
        await expect(page.get_by_test_id("checkpoint-notice")).to_contain_text("not given back")
        rewound = (await view.h.state(thread_id)).values["cost"]
        assert rewound["priced_calls"] == 3 and rewound["usd"] < spent["usd"]
        await expect(page.get_by_test_id("checkpoint")).to_have_count(len(rows) + 1)
        await expect(costs.first).to_have_text(format_cost(rewound))  # the newest checkpoint is the rewound state
        await expect(page.get_by_test_id("thread-spent")).to_have_text(total)
        await expect(page.get_by_test_id("cost-total")).to_have_text(total)
        await expect(page.locator('[data-testid="thread-item"]').get_by_test_id("thread-cost")).to_have_text(total)
        assert (await view.h.runtime.threads.spent(thread_id))["usd"] == pytest.approx(spent["usd"])

        # Running on from there adds to the total.
        assert (await view.post(f"/api/threads/{thread_id}/resume", {}))["status"] == 200
        await approve_until_done(view, thread_id)
        after = await view.h.runtime.threads.spent(thread_id)
        assert after["priced_calls"] == 5 and after["usd"] > spent["usd"]
        await expect(page.get_by_test_id("thread-spent")).to_have_text(format_cost(after))
        await expect(page.get_by_test_id("cost-total")).to_have_text(format_cost(after))


async def test_p04_d12_coding_result_tab_shows_one_combined_diff_and_a_hunk_links_to_its_event(tmp_path):
    script = Script(
        call("write_file", path="a.txt", content="alpha\nbeta\n"),
        call("write_file", path="docs/b.txt", content="bee\n"),
        call("write_file", path="a.txt", content="alpha\nbeta changed\n"),
        text("done"),
    )
    async with ui(tmp_path, script, safety="safe") as view:
        page = view.page
        thread_id = await view.start_run("write the files", safety="safe")
        await page.goto(f"{view.base}/threads/{thread_id}?tab=result")
        await view.wait_status(thread_id, "awaiting_approval")
        await expect(page.get_by_test_id("result-empty")).to_be_visible()

        await approve_until_done(view, thread_id)
        events = await view.h.events(thread_id)
        writes = [e for e in events if e.type == "tool_call" and e.data["tool"] == "write_file"]
        assert len(writes) == 3 and len([e for e in events if e.type == "snapshot"]) == 3

        # One diff for the whole run: two files, each once, from the first snapshot to the latest.
        files = page.get_by_test_id("diff-file")
        await expect(files).to_have_count(2)  # it filled in while the run went on
        await expect(page.get_by_test_id("result-summary")).to_contain_text("2 files changed")
        await expect(page.get_by_test_id("result-file")).to_have_count(2)
        assert [await files.nth(i).get_attribute("data-path") for i in range(2)] == ["a.txt", "docs/b.txt"]
        a, b = files.nth(0), files.nth(1)
        await expect(a.get_by_test_id("diff-hunk")).to_have_count(1)
        await expect(a.locator("pre.lines")).to_contain_text("+beta changed")
        lines = await a.locator("pre.lines span").all_inner_texts()
        assert [line.rstrip("\n") for line in lines] == ["+alpha", "+beta changed"]  # no trace of the step between
        await expect(b.locator("pre.lines")).to_contain_text("+bee")

        # Each hunk names the event that made it.
        await expect(b.get_by_test_id("hunk-event")).to_contain_text(f"event {writes[1].id}")
        link = a.get_by_test_id("hunk-event")
        await expect(link).to_contain_text(f"event {writes[2].id}")
        await link.click()
        await expect(page).to_have_url(re.compile(rf"/threads/{thread_id}\?event={writes[2].id}$"))
        await expect(page.get_by_test_id("timeline")).to_be_visible()
        chosen = page.locator(f"{EVENT}.selected")
        await expect(chosen).to_have_attribute("data-id", str(writes[2].id))
        await expect(chosen).to_be_in_viewport()
        await expect(page.get_by_test_id("tool-args")).to_contain_text("beta changed")


async def test_p04_d13_sandbox_pane_shows_a_commands_output_as_it_runs(tmp_path, docker):
    command = "echo first-line; sleep 6; echo second-line"
    script = Script(call("run_shell", command=command), text("done"))
    async with ui(tmp_path, script) as view:
        page = view.page
        thread_id = await view.start_run("run the command")
        await page.goto(f"{view.base}/threads/{thread_id}?tab=sandbox")

        live = page.get_by_test_id("sandbox-live-output")
        await expect(live).to_contain_text("first-line", timeout=30_000)
        await expect(page.get_by_test_id("sandbox-live-command")).to_have_text(f"$ {command}")
        # The command has not finished: there is no result yet, and no second line.
        assert not [e for e in await view.h.events(thread_id) if e.type == "tool_result"]
        assert "second-line" not in await live.inner_text()
        await expect(page.get_by_test_id("sandbox-run")).to_have_count(0)

        await view.wait_status(thread_id, "done", timeout=60)
        await expect(page.get_by_test_id("sandbox-live")).to_have_count(0)
        finished = page.get_by_test_id("sandbox-run")
        await expect(finished).to_have_count(1)
        await expect(finished).to_contain_text("first-line")
        await expect(finished).to_contain_text("second-line")
        await expect(finished).to_contain_text("exit 0")
        result = next(e for e in await view.h.events(thread_id) if e.type == "tool_result")
        assert result.data["exit_code"] == 0

        # A reload shows the finished command from the stored events.
        await page.reload()
        await expect(page.get_by_test_id("sandbox-run")).to_contain_text("second-line")


async def test_p04_d14_screenshots_of_inspector_inbox_checkpoints_and_result_are_saved(tmp_path):
    script = Script(
        call("write_file", path="greeting.py", content='def greet(name):\n    return f"Hello, {name}"\n'),
        call("write_file", path="README.md", content="# Greeting\n\nRun `python greeting.py`.\n"),
        call("write_file", path="greeting.py",
             content='def greet(name):\n    return f"Hello, {name}!"\n\n\nprint(greet("world"))\n'),
        text("Wrote greeting.py and README.md."),
        call("write_file", path="notes.txt", content="first\n"),
        call("write_file", path="config.json", content="{}\n"),
    )
    folder = SHOTS / "phase04"
    names = ("inspector", "inbox", "checkpoints", "result")
    for name in names:
        (folder / f"{name}.png").unlink(missing_ok=True)

    async with ui(tmp_path, script, safety="safe") as view:
        page = view.page
        thread_id = await run_approving(view, "Write a greeting module with a README")
        events = await view.h.events(thread_id)

        # Inspector: a model call, with the messages sent and the raw response.
        await view.open_thread(thread_id)
        executor = [e for e in events if e.type == "model_call" and e.data["role"] == "executor"]
        await page.locator(f'{EVENT}[data-id="{executor[1].id}"]').click()
        await expect(page.get_by_test_id("raw-response")).to_be_visible()
        await view.shot("phase04", "inspector")

        # Checkpoints: one selected, with a fork in the tree.
        at_gate = await gates(view, thread_id)
        await page.goto(f"{view.base}/threads/{thread_id}?tab=checkpoints&checkpoint={at_gate[2]['checkpoint_id']}")
        await expect(page.get_by_test_id("checkpoint-file")).to_have_count(2)
        await page.get_by_test_id("fork").click()
        await expect(page.get_by_test_id("fork-tree").locator(".vue-flow__node")).to_have_count(2)
        await expect(page.get_by_test_id("fork-tree").locator(".vue-flow__edge")).to_have_count(1)
        await view.shot("phase04", "checkpoints")

        # Result: the combined diff.
        await page.goto(f"{view.base}/threads/{thread_id}?tab=result")
        await expect(page.get_by_test_id("diff-file")).to_have_count(2)
        await view.shot("phase04", "result")

        # Inbox: approvals waiting in two threads.
        for task in ("Keep notes while refactoring", "Add a config file"):
            await view.wait_status(await view.start_run(task, safety="safe"), "awaiting_approval")
        await page.goto(f"{view.base}/inbox")
        await expect(page.get_by_test_id("inbox-item")).to_have_count(2)
        await expect(page).to_have_title("(2) Agent")
        await view.shot("phase04", "inbox")

    for name in names:
        data = (folder / f"{name}.png").read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 20_000, name
