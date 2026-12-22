"""The live run view: graph, live output, run control, approvals, status bar, cost."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from playwright.async_api import expect
from pydantic_ai.models.function import DeltaToolCall

from app.config import Endpoint
from app.events import format_cost
from app.main import cli_approver
from app.runs import effective_status, run_thread
from tests.conftest import FakeOpenAI, Script, call, harness, make_settings, text, untrusted_extras
from tests.ui.kit import ui

ROOT = Path(__file__).resolve().parents[2]


def gated(gate: asyncio.Event, before: list[Any], after: list[Any], seen: dict[str, Any] | None = None):
    """A scripted reply that streams `before`, waits for the gate, then streams `after`."""

    def entry(messages: list[Any]):
        async def stream():
            try:
                for chunk in before:
                    yield chunk
                await gate.wait()
                for chunk in after:
                    yield chunk
            except BaseException:
                if seen is not None:
                    seen["cancelled"] = True
                raise

        return stream()

    return entry


def tool_chunk(tool: str, **args: Any) -> dict[int, DeltaToolCall]:
    return {0: DeltaToolCall(name=tool, json_args=json.dumps(args), tool_call_id=f"call_{tool}")}


async def node_names(view, thread_id: str) -> list[str]:
    return [e.data["name"] for e in await view.h.events(thread_id) if e.type == "node"]


async def test_p03_d05_graph_nodes_highlight_in_order_and_the_graph_is_rendered_once(tmp_path):
    gate = asyncio.Event()
    script = Script(gated(gate, [], [tool_chunk("write_file", path="a.txt", content="x\n")]), text("done"))
    async with ui(tmp_path, script) as view:
        page = view.page

        async def slow_nodes(event):  # give the browser time to show each node
            if event.type == "node":
                await asyncio.sleep(0.25)

        view.h.runtime.bus.subscribe(slow_nodes)
        thread_id = await view.start_run()
        await page.goto(f"{view.base}/threads/{thread_id}?tab=graph")
        graph = page.get_by_test_id("graph-svg")
        await expect(graph.locator(".gnode.active")).to_have_attribute("data-node", "Execute")
        # The nodes come from the compiled graph.
        drawn = set(await graph.locator(".gnode[data-node]").evaluate_all("els => els.map(e => e.dataset.node)"))
        compiled = {n for n in view.h.graph.get_graph().nodes if not n.startswith("__")}
        assert drawn == compiled and {"RecallMemory", "Plan", "Execute", "ApprovalGate", "TestAndVerify", "Reflect"} <= drawn
        assert set(await graph.locator(".gnode.visited").evaluate_all("els => els.map(e => e.dataset.node)")) == {
            "RecallMemory", "Plan", "Execute"}
        assert await page.get_by_test_id("trace-name").all_inner_texts() == ["RecallMemory", "Plan", "Execute"]

        await page.evaluate(
            """() => {
                const host = document.querySelector('[data-testid="graph-svg"]')
                window.__svg = host.querySelector('.vue-flow')
                window.__seen = []
                new MutationObserver(() => {
                    const active = host.querySelector('.gnode.active')
                    const name = active ? active.dataset.node : null
                    if (name !== window.__seen[window.__seen.length - 1]) window.__seen.push(name)
                }).observe(host, {subtree: true, attributes: true, attributeFilter: ['class']})
            }"""
        )
        gate.set()
        await view.wait_status(thread_id, "done")
        await expect(graph.locator(".gnode.active")).to_have_count(0)  # the run ended

        order = await node_names(view, thread_id)
        assert order[:3] == ["RecallMemory", "Plan", "Execute"] and order[-1] == "Reflect"
        seen = [name for name in await page.evaluate("() => window.__seen") if name]
        assert seen == order[3:], (seen, order)

        # Switching tabs and receiving events never re-rendered it.
        await page.get_by_test_id("tab-timeline").click()
        await expect(page.get_by_test_id("timeline")).to_be_visible()
        await expect(page.get_by_test_id("graph")).to_be_hidden()
        await page.get_by_test_id("tab-graph").click()
        await expect(page.get_by_test_id("timeline")).to_be_hidden()
        assert await page.evaluate("() => window.__graphRenders") == 1
        assert await page.evaluate(
            "() => document.querySelector('[data-testid=\"graph-svg\"] .vue-flow') === window.__svg") is True


async def test_p03_d06_model_text_appears_before_the_call_completes_and_final_text_equals_deltas(tmp_path):
    gate = asyncio.Event()
    script = Script(gated(gate, ["alpha ", "beta "], ["gamma"]))
    async with ui(tmp_path, script) as view:
        page = view.page
        deltas: dict[str, list[str]] = {}

        def record(event):
            if event.type == "model_delta":
                deltas.setdefault(event.data["call"], []).append(event.data["text"])

        view.h.runtime.bus.subscribe(record, transient=True)
        thread_id = await view.start_run()
        await view.open_thread(thread_id)

        live = page.get_by_test_id("live-text")
        await expect(live).to_have_text("alpha beta ", use_inner_text=False)
        # The call has not completed: nothing of it is stored yet.
        stored = [e for e in await view.h.events(thread_id) if e.type == "model_call"]
        assert [e.data["role"] for e in stored] == ["planner"]
        assert not gate.is_set()

        gate.set()
        await view.wait_status(thread_id, "done")
        await expect(page.get_by_test_id("live-call")).to_have_count(0)
        final = page.locator('[data-testid="event"][data-type="model_call"]').last.get_by_test_id("event-text")
        await expect(final).to_have_text("alpha beta gamma")

        calls = [e for e in await view.h.events(thread_id) if e.type == "model_call"]
        assert len(calls) == 2 and len(deltas) == 2
        for event in calls:
            assert event.data["text"] == "".join(deltas[event.data["call"]])
        assert calls[1].data["text"] == "alpha beta gamma"
        assert not any(e.type in ("model_delta", "model_start") for e in await view.h.events(thread_id))


async def test_p03_d07_stop_cancels_model_call_and_sandbox_command_leaves_no_partial_file(tmp_path, docker):
    gate = asyncio.Event()
    seen: dict[str, Any] = {}
    big = "line\n" * 20_000
    script = Script(
        # Thread 1: a write, then a model call that is stopped part-way.
        call("write_file", path="a.txt", content=big),
        gated(gate, ["thinking "], ["never sent"], seen),
        # After resume, the node runs again from its checkpoint.
        call("write_file", path="a.txt", content=big),
        text("finished after resume"),
        # Thread 2: a sandbox command that is stopped while it runs.
        call("run_shell", command="echo started > marker.txt; sleep 300; echo finished > late.txt"),
        text("the command was skipped"),
    )
    async with ui(tmp_path, script) as view:
        page = view.page

        # --- a model call in flight ---
        first = await view.start_run("write, then think")
        await view.open_thread(first)
        await expect(page.get_by_test_id("live-text")).to_contain_text("thinking")
        requests = script.calls
        await page.get_by_test_id("stop").click()
        await expect(page.get_by_test_id("run-status")).to_have_text("stopped")
        await expect(page.get_by_test_id("guard-status")).to_contain_text("stopped")
        await expect(page.get_by_test_id("live-call")).to_have_count(0)

        assert seen.get("cancelled") is True and not gate.is_set()
        assert not view.manager.active(first)
        await asyncio.sleep(0.3)
        assert script.calls == requests  # nothing further was sent to the model
        workspace = view.h.workspace(first)
        assert [p.name for p in workspace.iterdir()] == ["a.txt"]  # no temporary or partial file
        assert (workspace / "a.txt").read_text(encoding="utf-8") == big
        state = await view.h.state(first)
        assert state.next == ("Execute",)  # the interrupted node left no checkpoint
        events = await view.h.events(first)
        assert [e.data["action"] for e in events if e.type == "control"] == ["stopped"]
        assert events[-1].type == "run_end" and events[-1].data["status"] == "stopped"
        # The cancelled call is not in the ledger: only the two calls that completed.
        assert [e.data["role"] for e in events if e.type == "model_call"] == ["planner", "executor"]

        # A stopped run can be resumed.
        await page.get_by_test_id("resume").click()
        values = await view.wait_status(first, "done")
        assert values["result"] == "finished after resume"
        await expect(page.get_by_test_id("run-status")).to_have_text("finished")

        # --- a sandbox command in flight ---
        second = await view.start_run("run a long command")
        await view.open_thread(second)
        workspace = view.h.workspace(second)

        def containers() -> list[str]:
            out = subprocess.run(["docker", "ps", "--filter", "name=agent-sbx-", "--format", "{{.Names}}"],
                                 capture_output=True, text=True, timeout=30).stdout
            return out.split()

        before = set(await asyncio.to_thread(containers))
        deadline = time.monotonic() + 60
        while not (workspace / "marker.txt").exists():
            assert time.monotonic() < deadline, "the container never started"
            await asyncio.sleep(0.1)
        running = set(await asyncio.to_thread(containers)) - before
        assert len(running) == 1
        started = time.monotonic()
        await page.get_by_test_id("stop").click()
        await expect(page.get_by_test_id("run-status")).to_have_text("stopped", timeout=30_000)
        assert time.monotonic() - started < 30  # far less than the command's 300 seconds
        assert not (running & set(await asyncio.to_thread(containers)))  # the container was killed
        assert not (workspace / "late.txt").exists()
        assert (await view.h.state(second)).next == ("Execute",)
        info = await view.h.runtime.threads.get(second)
        assert info.control == "stopped"


async def test_p03_d08_pause_lets_the_current_node_finish_then_parks_and_resume_continues(tmp_path):
    gate = asyncio.Event()
    script = Script(gated(gate, ["working "], [tool_chunk("write_file", path="p.txt", content="made\n")]),
                    text("node finished"))
    async with ui(tmp_path, script) as view:
        page = view.page
        thread_id = await view.start_run()
        await view.open_thread(thread_id)
        await expect(page.get_by_test_id("live-text")).to_contain_text("working")

        await page.get_by_test_id("pause").click()
        await expect(page.get_by_test_id("pause")).to_be_disabled()
        # Pause does not interrupt: the node is still running.
        await asyncio.sleep(0.3)
        assert view.manager.active(thread_id) and not (view.h.workspace(thread_id) / "p.txt").exists()
        await expect(page.get_by_test_id("run-status")).to_have_text("running")

        gate.set()
        values = await view.wait_status(thread_id, "paused")
        # The node finished its work before the run parked.
        assert (view.h.workspace(thread_id) / "p.txt").read_text(encoding="utf-8") == "made\n"
        assert values["result"] == "node finished"
        state = await view.h.state(thread_id)
        assert state.next == ("Monitor",)  # Phase 5: the Monitor follows Execute
        assert (await node_names(view, thread_id))[-1] == "Execute"
        await expect(page.get_by_test_id("run-status")).to_have_text("paused")
        await expect(page.get_by_test_id("stop")).to_have_count(0)

        await page.get_by_test_id("resume").click()
        await view.wait_status(thread_id, "done")
        await expect(page.get_by_test_id("run-status")).to_have_text("finished")
        events = await view.h.events(thread_id)
        assert [e.data["action"] for e in events if e.type == "control"] == ["paused", "resumed"]
        assert (await node_names(view, thread_id))[-1] == "Reflect"
        assert script.calls == 3  # planner, then the two executor replies: nothing ran twice


def _stop_facts(snapshot, info, events) -> dict[str, Any]:
    return {
        "status": effective_status(snapshot.values, info.control),
        "control": info.control,
        "next": snapshot.next,
        "checkpointed_status": snapshot.values["status"],
        "nodes": [e.data["name"] for e in events if e.type == "node"],
        "control_events": [e.data["action"] for e in events if e.type == "control"],
        "ends": [e.data["status"] for e in events if e.type == "run_end"],
        "model_calls": [e.data["role"] for e in events if e.type == "model_call"],
    }


async def test_p03_d09_ctrl_c_in_the_cli_takes_the_same_stop_path_and_leaves_the_same_state(tmp_path, fake_server):
    data = tmp_path / "cli" / "data"
    env_file = tmp_path / "cli.env"
    env_file.write_text(
        f"BASE_URL={fake_server}\nMODEL=some-local-model\nCONTEXT_WINDOW=8192\nDATA_DIR={data.as_posix()}\n",
        encoding="utf-8",
    )
    argv = [sys.executable, "-m", "app.main", "--safety", "sandboxed", "--thread-id", "c1",
            "--env-file", str(env_file)]

    # The planner answers at once; the executor's call hangs, so it is in flight.
    FakeOpenAI.delay_after = 1
    FakeOpenAI.delay = 60
    names = ("BASE_URL", "MODEL", "API_KEY", "DATA_DIR", "CONTEXT_WINDOW", "PRICE_IN", "PRICE_OUT",
             "MAX_STEPS", "MAX_COST_USD", "MAX_TOOL_RETRIES", "MAX_OUTPUT_TOKENS", "TEST_COMMAND")
    env = {k: v for k, v in os.environ.items() if k not in names} | {"PYTHONIOENCODING": "utf-8"}
    proc = await asyncio.to_thread(
        lambda: subprocess.Popen(argv + ["write a greeting"], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                 creationflags=subprocess.CREATE_NEW_PROCESS_GROUP))
    try:
        deadline = time.monotonic() + 60
        while len(FakeOpenAI.requests) < 2:
            assert proc.poll() is None, proc.stdout.read()
            assert time.monotonic() < deadline, "the CLI never reached the model call"
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.5)
        proc.send_signal(signal.CTRL_BREAK_EVENT)  # what the console sends for Ctrl+C / Ctrl+Break
        output, _ = await asyncio.to_thread(proc.communicate, None, 30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 130, output
    assert "[control] stopped" in output and "status=stopped" in output
    assert "agent --thread-id c1 --resume" in output
    assert "Traceback" not in output

    FakeOpenAI.delay = 0
    async with harness(make_settings(tmp_path / "cli", safety="sandboxed"), Script()) as h:
        cli = _stop_facts(await h.state("c1"), await h.runtime.threads.get("c1"), await h.events("c1"))
    assert cli["status"] == "stopped" and cli["next"] == ("Execute",)

    # The same run, stopped from the UI at the same point.
    gate = asyncio.Event()
    async with ui(tmp_path / "ui", Script(gated(gate, [], ["never"]))) as view:
        thread_id = await view.start_run("write a greeting")
        await view.open_thread(thread_id)
        await expect(view.page.get_by_test_id("live-call")).to_be_visible()
        await view.page.get_by_test_id("stop").click()
        await expect(view.page.get_by_test_id("run-status")).to_have_text("stopped")
        via_ui = _stop_facts(await view.h.state(thread_id), await view.h.runtime.threads.get(thread_id),
                             await view.h.events(thread_id))
    assert cli == via_ui

    # And the stopped CLI run resumes from the command line.
    done = await asyncio.to_thread(
        lambda: subprocess.run(argv + ["--resume"], cwd=ROOT, env=env, capture_output=True, text=True,
                               encoding="utf-8", timeout=120))
    assert done.returncode == 0, done.stdout + done.stderr
    assert "status=done" in done.stdout and "[control] resumed" in done.stdout
    assert (data / "local" / "workspaces" / "c1" / "greeting.txt").read_text(encoding="utf-8") == "hi from http\n"


async def test_p03_d10_limits_can_be_lowered_for_a_running_thread_and_raising_is_rejected(tmp_path):
    gate = asyncio.Event()
    script = Script(
        gated(gate, ["first "], [tool_chunk("write_file", path="one.txt", content="1\n")]),
        call("write_file", path="two.txt", content="2\n"),
        text("should not get here"),
    )
    async with ui(tmp_path, script) as view:
        page = view.page
        thread_id = await view.start_run()
        await view.open_thread(thread_id)
        await expect(page.get_by_test_id("live-text")).to_contain_text("first")
        await expect(page.get_by_test_id("steps")).to_have_text("1 of 30")

        # Raising is refused: by the UI's request, and by the server directly.
        steps = page.get_by_test_id("limit-steps")
        await steps.fill("50")
        await page.get_by_test_id("limits-apply").click()
        await expect(page.get_by_test_id("limits-message")).to_contain_text("can only be lowered")
        raised = await view.post(f"/api/threads/{thread_id}/limits", {"max_steps": 31})
        assert raised["status"] == 403 and raised["body"]["guard"] == "limits"
        assert view.h.runtime.limits_for(thread_id).max_steps == 30
        for body in ({"max_output_tokens": 1}, {"max_steps": -1}, {"max_steps": "2"}):
            assert (await view.post(f"/api/threads/{thread_id}/limits", body))["status"] in (400, 409)

        # Lowering works while the run is going and takes effect at the next call.
        await steps.fill("2")
        await page.get_by_test_id("limits-apply").click()
        await expect(page.get_by_test_id("limits-message")).to_have_text("Limits lowered.")
        await expect(page.get_by_test_id("steps")).to_have_text("1 of 2")
        assert view.manager.active(thread_id)

        gate.set()
        values = await view.wait_status(thread_id, "max_steps")
        assert values["step_count"] == 2 and script.calls == 2  # the third call was never made
        assert (view.h.workspace(thread_id) / "one.txt").exists()
        assert not (view.h.workspace(thread_id) / "two.txt").exists()
        await expect(page.get_by_test_id("run-status")).to_have_text("ended: max steps")

        # A cost cap can be set where there was none, then only lowered.
        assert (await view.post(f"/api/threads/{thread_id}/limits", {"max_cost_usd": 1.5}))["status"] == 200
        assert (await view.post(f"/api/threads/{thread_id}/limits", {"max_cost_usd": 2}))["status"] == 403
        assert (await view.post(f"/api/threads/{thread_id}/limits", {"max_steps": 3}))["status"] == 403
        info = await view.h.runtime.threads.get(thread_id)
        assert info.limits == {"max_steps": 2, "max_cost_usd": 1.5}  # stored, so a restart keeps them


def _comparable(events) -> list[tuple[str, dict[str, Any]]]:
    drop = {"tool_call_id", "call", "sha", "cost", "duration"}
    return [(e.type, {k: v for k, v in e.data.items() if k not in drop}) for e in events]


async def test_p03_d11_approve_edit_reject_from_the_ui_survive_restart_and_match_the_cli(tmp_path):
    def steps():
        return [
            call("write_file", path="a.txt", content="approved\n"), text("one done"),
            call("write_file", path="b.txt", content="original\n"), text("two done"),
            call("write_file", path="c.txt", content="unwanted\n"), text("three done"),
            call("write_file", path="d.txt", content="after restart\n"),
        ]

    script = Script(*steps())
    async with ui(tmp_path, script, safety="safe") as view:
        page = view.page

        async def gate_for(task: str) -> str:
            thread_id = await view.start_run(task, safety="safe")
            await view.wait_status(thread_id, "awaiting_approval")
            await view.open_thread(thread_id)
            await expect(page.get_by_test_id("approval-panel")).to_be_visible()
            return thread_id

        # Approve.
        t1 = await gate_for("approve it")
        await expect(page.get_by_test_id("pending-tool")).to_have_text("write_file")
        await expect(page.get_by_test_id("pending-args")).to_contain_text('"path": "a.txt"')
        await expect(page.get_by_test_id("pending-reason")).to_contain_text("safety tier")
        await expect(page.locator('[data-testid="thread-item"]').first.get_by_test_id("needs-you")).to_be_visible()
        assert not (view.h.workspace(t1) / "a.txt").exists()
        await page.get_by_test_id("approve").click()
        await view.wait_status(t1, "done")
        assert (view.h.workspace(t1) / "a.txt").read_text(encoding="utf-8") == "approved\n"
        await expect(page.get_by_test_id("approval-panel")).to_have_count(0)

        # Edit: the call runs with the edited arguments.
        t2 = await gate_for("edit it")
        await page.get_by_test_id("edit").click()
        await page.get_by_test_id("edit-args").fill("not json")
        await page.get_by_test_id("edit-save").click()
        await expect(page.get_by_test_id("approval-error")).to_contain_text("not valid JSON")
        await page.get_by_test_id("edit-args").fill(json.dumps({"path": "b.txt", "content": "edited\n"}))
        await page.get_by_test_id("edit-save").click()
        await view.wait_status(t2, "done")
        assert (view.h.workspace(t2) / "b.txt").read_text(encoding="utf-8") == "edited\n"

        # Reject: nothing is written and the model is told why.
        t3 = await gate_for("reject it")
        await page.get_by_test_id("reject").click()
        await page.get_by_test_id("reject-reason").fill("not this file")
        await page.get_by_test_id("reject-confirm").click()
        await view.wait_status(t3, "done")
        assert not (view.h.workspace(t3) / "c.txt").exists()
        told = [str(p.content) for m in script.requests[-1][1] for p in m.parts if p.part_kind == "tool-return"]
        assert told == ["not this file"]
        decisions = [e.data["decision"] for t in (t1, t2, t3) for e in await view.h.events(t) if e.type == "approval_decision"]
        assert decisions == ["approve", "edit", "reject"]

        # A run left at the gate when the server goes away.
        t4 = await gate_for("wait across a restart")

    # The server, the browser and the process state are gone. A new server on the same data:
    async with ui(tmp_path, Script(text("four done")), safety="safe") as view:
        page = view.page
        assert not view.manager.active(t4)
        await view.open_thread(t4)
        await expect(page.get_by_test_id("run-status")).to_have_text("waiting on you")
        await expect(page.get_by_test_id("pending-args")).to_contain_text('"path": "d.txt"')
        await page.get_by_test_id("approve").click()
        values = await view.wait_status(t4, "done")
        assert values["result"] == "four done"
        assert (view.h.workspace(t4) / "d.txt").read_text(encoding="utf-8") == "after restart\n"

    # The same run approved from the UI and from the CLI prompt gives the same result.
    def same_run() -> Script:
        return Script(call("write_file", path="same.txt", content="x\n"),
                      call("write_file", path="other.txt", content="y\n"), text("both written"))

    async with ui(tmp_path / "via-ui", same_run(), safety="safe") as view:
        via_ui = await view.start_run("write two files", safety="safe")
        await view.open_thread(via_ui)
        for _ in range(2):
            await view.wait_status(via_ui, "awaiting_approval")
            await expect(view.page.get_by_test_id("approve")).to_be_visible()
            await view.page.get_by_test_id("approve").click()
            await expect(view.page.get_by_test_id("approve")).to_have_count(0)
        ui_values = await view.wait_status(via_ui, "done")
        ui_events = _comparable(await view.h.events(via_ui))
        ui_files = {p.name: p.read_text(encoding="utf-8") for p in view.h.workspace(via_ui).iterdir()}

    async with harness(make_settings(tmp_path / "via-cli", safety="safe"), same_run()) as h:
        approver = cli_approver(read=lambda _: "a", write=lambda _: None)
        cli_values = await run_thread(h.runtime, h.graph, "cli1", task="write two files", approver=approver)
        cli_events = _comparable(await h.events("cli1"))
        cli_files = {p.name: p.read_text(encoding="utf-8") for p in h.workspace("cli1").iterdir()}

    assert ui_files == cli_files == {"same.txt": "x\n", "other.txt": "y\n"}
    assert ui_events == cli_events
    for key in ("status", "result", "step_count", "tainted_by_untrusted", "plan", "cost"):
        assert ui_values[key] == cli_values[key], key


async def test_p03_d12_status_bar_shows_tier_taint_policy_model_status_and_updates_on_taint(tmp_path):
    first, second = asyncio.Event(), asyncio.Event()
    url = "https://example.com/page"
    script = Script(gated(first, [], [tool_chunk("fetch_untrusted", url=url)]), gated(second, ["read it "], ["all"]))
    async with ui(tmp_path, script, runtime_kwargs=untrusted_extras()) as view:
        page = view.page
        thread_id = await view.start_run()
        await view.open_thread(thread_id)
        bar = page.get_by_test_id("status-bar")
        await expect(bar.get_by_test_id("guard-tier")).to_have_text("safetysandboxed")
        await expect(bar.get_by_test_id("guard-policy")).to_have_text("policyopen")
        await expect(bar.get_by_test_id("guard-model")).to_have_text("model" + view.h.settings.endpoint.model)
        await expect(bar.get_by_test_id("guard-status")).to_have_text("statusrunning")
        taint = bar.get_by_test_id("guard-taint")
        await expect(taint).to_have_text("contentclean")

        first.set()  # the tool brings untrusted content in; the node is still running
        await expect(taint).to_have_text("contenttaintedhttps://example.com/page")
        await expect(taint).to_have_attribute("title", __import__("re").compile("web " + url))
        assert view.manager.active(thread_id) and not second.is_set()
        await expect(bar.get_by_test_id("guard-status")).to_have_text("statusrunning")

        second.set()
        await view.wait_status(thread_id, "done")
        await expect(bar.get_by_test_id("guard-status")).to_have_text("statusfinished")
        await expect(taint).to_have_text("contenttaintedhttps://example.com/page")
        await page.reload()  # and it is the stored state, not only what the stream said
        await expect(page.get_by_test_id("guard-taint")).to_have_text("contenttaintedhttps://example.com/page")

    # The other statuses: waiting on you, in the safe tier.
    async with ui(tmp_path / "safe", Script(call("write_file", path="a", content="b")), safety="safe") as view:
        thread_id = await view.start_run(safety="safe")
        await view.wait_status(thread_id, "awaiting_approval")
        await view.open_thread(thread_id)
        await expect(view.page.get_by_test_id("guard-status")).to_have_text("statuswaiting on you")
        await expect(view.page.get_by_test_id("guard-tier")).to_have_text("safetysafe")


async def test_p03_d13_cost_header_updates_per_model_call_and_matches_the_cli_total(tmp_path):
    async def run_with(folder: str, endpoint: Endpoint | None, expect_total: str, per_call: str):
        gate = asyncio.Event()
        script = Script(gated(gate, ["one "], ["two"]))
        settings = make_settings(tmp_path / folder, safety="sandboxed", **({"endpoint": endpoint} if endpoint else {}))
        async with ui(tmp_path / folder, script, settings=settings) as view:
            page = view.page
            thread_id = await view.start_run()
            await view.open_thread(thread_id)
            await expect(page.get_by_test_id("live-text")).to_contain_text("one")
            # After the first call only.
            one = await view.h.runtime.threads.spent(thread_id)
            assert one["priced_calls"] + one["local_calls"] + one["unknown_calls"] == 1
            await expect(page.get_by_test_id("cost-total")).to_have_text(format_cost(one))
            await expect(page.get_by_test_id("cost-tokens")).to_have_text(
                f"{one['tokens_in']} in / {one['tokens_out']} out tokens")

            gate.set()
            await view.wait_status(thread_id, "done")
            spent = await view.h.runtime.threads.spent(thread_id)
            assert spent["tokens_in"] > one["tokens_in"]
            # The header shows what the CLI prints as its total.
            total = format_cost(spent)
            assert total == expect_total.format(usd=spent["usd"])
            cli_line = [line for line in view.h.lines if line.startswith("[total]")][-1]
            assert cli_line.endswith(f"tokens in={spent['tokens_in']} out={spent['tokens_out']} cost={total}")
            await expect(page.get_by_test_id("cost-total")).to_have_text(total)
            await expect(page.get_by_test_id("cost-tokens")).to_have_text(
                f"{spent['tokens_in']} in / {spent['tokens_out']} out tokens")
            # Each call shows its own tokens and cost, and the thread list agrees.
            subs = await page.locator('[data-testid="event"][data-type="model_call"] .sub').all_inner_texts()
            assert len(subs) == 2 and all(per_call in s for s in subs), subs
            await expect(page.get_by_test_id("thread-cost")).to_have_text(total)
            await page.reload()  # recomputed from the stored events
            await expect(page.get_by_test_id("cost-total")).to_have_text(total)
            return spent

    local = await run_with("local", None, "local, no charge", "local, no charge")
    assert local["usd"] == 0 and local["local_calls"] == 2 and local["tokens_in"] > 0

    priced = await run_with("priced", Endpoint("https://api.example.com/v1", "paid", "k", 8192, 3.0, 15.0),
                            "${usd:.4f}", "out \u00b7 $0.0")
    assert priced["usd"] > 0 and priced["priced_calls"] == 2

    unknown = await run_with("unknown", Endpoint("https://api.example.com/v1", "unpriced", "k", 8192, None, None),
                             "unknown (2 call(s) with price not set)", "price not set")
    assert unknown["unknown_calls"] == 2
    # A total that includes an unpriced call never reads as an exact amount.
    assert format_cost({**priced, "unknown_calls": 1}).startswith("at least $")
