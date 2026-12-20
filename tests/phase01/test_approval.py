"""Approval gate: pause, resume, reject, edit, and the gate reason."""

from __future__ import annotations

from app.main import cli_approver
from app.state import unpack_history
from tests.conftest import Script, approve_all, call, harness, text, tool_returns

WRITE = dict(path="out/hello.txt", content="hello\n")


async def test_p01_d01_proposed_write_pauses_and_file_is_absent_until_approved(settings):
    script = Script(call("write_file", **WRITE), text("done"))
    async with harness(settings, script) as h:
        values = await h.run()  # no approver: the run stays paused
        target = h.workspace() / "out" / "hello.txt"

        assert values["status"] == "awaiting_approval"
        assert (await h.state()).next == ("ApprovalGate",)
        assert not target.exists()
        assert script.calls == 2  # planner + the executor call that proposed the write

        seen: list = []
        values = await h.resume(approver=approve_all(seen))
        assert values["status"] == "done"
        assert target.read_text(encoding="utf-8") == "hello\n"
        assert [c["tool"] for c in seen] == ["write_file"]


async def test_p01_d02_resume_after_kill_runs_the_stored_call_before_any_model_call(settings):
    # First process: runs to the pause, then goes away.
    first = Script(call("write_file", **WRITE))
    async with harness(settings, first) as h:
        await h.run()
        stored = (await h.state()).values["pending_call"]["calls"][0]
        target = h.workspace() / "out" / "hello.txt"
    assert stored["args"] == WRITE and not target.exists()

    # Second process: a fresh runtime and a fresh model over the same DATA_DIR.
    seen_file_at_first_model_call: list[bool] = []

    def after_resume(messages):
        seen_file_at_first_model_call.append(target.exists())
        return text("done")

    second = Script(after_resume)
    async with harness(settings, second) as h:
        before = len(await h.events())
        values = await h.resume(approver=approve_all([]))
        events = (await h.events())[before:]

    assert values["status"] == "done"
    assert target.read_text(encoding="utf-8") == "hello\n"
    # The stored call ran, with the stored arguments, before the first model call.
    kinds = [e.type for e in events]
    tool_at = kinds.index("tool_call")
    assert events[tool_at].data == {"tool": "write_file", "args": stored["args"]}
    assert "model_call" not in kinds[:tool_at]
    assert seen_file_at_first_model_call == [True]
    assert second.calls == 1
    # And the model's first request after the resume already holds the result.
    assert tool_returns(second.requests[0][1], "write_file")


async def test_p01_d03_reject_and_edit_work_from_the_cli_prompt(settings):
    # Reject: nothing is written, and the model is told why.
    script = Script(call("write_file", **WRITE), text("stopped"))
    answers = iter(["r", "not this file"])
    out: list[str] = []
    async with harness(settings, script) as h:
        values = await h.run("reject", approver=cli_approver(lambda _: next(answers), out.append))
        assert values["status"] == "done"
        assert not (h.workspace("reject") / "out" / "hello.txt").exists()
        assert tool_returns(script.requests[-1][1], "write_file") == ["not this file"]
        decisions = [e.data["decision"] for e in await h.events("reject") if e.type == "approval_decision"]
        assert decisions == ["reject"]

    # Edit: the call runs with the edited arguments, not the proposed ones.
    script = Script(call("write_file", **WRITE), text("done"))
    answers = iter(["x", "e", "{not json", "e", '{"path": "edited.txt", "content": "edited\\n"}'])
    out = []
    async with harness(settings, script) as h:
        values = await h.run("edit", approver=cli_approver(lambda _: next(answers), out.append))
        ws = h.workspace("edit")
        assert values["status"] == "done"
        assert (ws / "edited.txt").read_text(encoding="utf-8") == "edited\n"
        assert not (ws / "out" / "hello.txt").exists()
        executed = [e.data for e in await h.events("edit") if e.type == "tool_call"]
        assert executed == [{"tool": "write_file", "args": {"path": "edited.txt", "content": "edited\n"}}]
    assert any("please answer" in line for line in out)
    assert any("not valid JSON" in line for line in out)


async def test_p01_d18_approval_request_carries_the_gate_reason_and_cli_prints_it(settings):
    script = Script(call("write_file", **WRITE))
    async with harness(settings, script) as h:
        await h.run()
        requests = [e for e in await h.events() if e.type == "approval_request"]
        assert len(requests) == 1
        assert requests[0].data["reason"] == "tier"
        assert requests[0].data["reasons"] == ["tier"]
        assert requests[0].data["tool"] == "write_file"
        printed = [line for line in h.lines if line.startswith("[approval]")]
        assert len(printed) == 1 and "(reason: tier)" in printed[0]


async def test_p01_d14_history_is_stored_as_a_string_and_schema_mismatch_raises(settings):
    import pytest
    from pydantic_ai import ModelRequest, ModelResponse

    from app.state import HISTORY_SCHEMA, HistorySchemaMismatch

    def walk(value):
        assert not isinstance(value, (ModelRequest, ModelResponse)), "ModelMessage found in state"
        assert value is None or isinstance(value, (str, int, float, bool, list, dict)), type(value)
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    script = Script(call("write_file", **WRITE), text("done"))
    async with harness(settings, script) as h:
        await h.run()
        live = (await h.state()).values

    # Read back through a new connection: this is what the checkpoint holds.
    async with harness(settings, script) as h:
        values = (await h.state()).values
        walk(values)
        assert values["history_schema"] == HISTORY_SCHEMA
        assert set(values["histories"]) == {"planner", "executor"}
        assert all(isinstance(v, str) for v in values["histories"].values())
        assert values["histories"] == live["histories"]
        messages = unpack_history(values["histories"]["executor"])
        assert [m.kind for m in messages] == ["request", "response"]
        assert messages[1].parts[0].tool_name == "write_file"
        assert messages[1].parts[0].args_as_dict() == WRITE

        # A history written by another pydantic-ai version is refused, by name.
        config = {"configurable": {"thread_id": "t1"}}
        await h.graph.aupdate_state(config, {"history_schema": "0.0.1"})
        with pytest.raises(HistorySchemaMismatch) as caught:
            await h.resume(approver=approve_all([]))
        assert "0.0.1" in str(caught.value) and HISTORY_SCHEMA in str(caught.value)
        assert not (h.workspace() / "out" / "hello.txt").exists()


async def test_several_writes_in_one_reply_are_each_approved_and_all_run(settings):
    from pydantic_ai import ModelResponse, ToolCallPart

    both = ModelResponse(parts=[
        ToolCallPart("write_file", {"path": "a.txt", "content": "A"}),
        ToolCallPart("write_file", {"path": "b.txt", "content": "B"}),
        ToolCallPart("write_file", {"path": "c.txt", "content": "C"}),
    ])
    script = Script(both, text("done"))
    async with harness(settings, script) as h:
        seen: list = []
        values = await h.run(approver=approve_all(seen))
        assert values["status"] == "done" and len(seen) == 3
        assert sorted(p.name for p in h.workspace().iterdir()) == ["a.txt", "b.txt", "c.txt"]
        events = await h.events()
        assert [e.id for e in events] == list(range(1, len(events) + 1))
        assert sum(e.type == "approval_request" for e in events) == 3


async def test_concurrent_events_get_distinct_increasing_ids(tmp_path):
    import asyncio

    from app.events import EventBus

    async with EventBus(tmp_path / "e.sqlite") as bus:
        await asyncio.gather(*(bus.emit("t", "node", {"name": str(i)}) for i in range(50)))
        assert [e.id for e in await bus.history("t")] == list(range(1, 51))
