"""Step, retry, cost and context limits; cost states."""

from __future__ import annotations

from app.config import Endpoint
from app.costs import cost_of_call
from app.events import format_call_cost, format_cost
from app.state import empty_cost, sum_cost
from tests.conftest import Script, call, harness, make_settings, text, tool_returns

REMOTE_PRICED = Endpoint(
    base_url="https://models.example.test/v1", model="m", api_key="k",
    context_window=100_000, price_in=1000.0, price_out=1000.0,
)
REMOTE_UNPRICED = Endpoint(
    base_url="https://models.example.test/v1", model="m", api_key="k", context_window=100_000
)


async def test_p01_d04_max_steps_and_max_tool_retries_end_the_run_with_a_clear_status(tmp_path):
    # MAX_STEPS: the model never stops asking to read; the run is stopped.
    script = Script(call("list_files", path="."), repeat_last=True)
    async with harness(make_settings(tmp_path / "a", max_steps=3), script) as h:
        values = await h.run()
        assert values["status"] == "max_steps"
        assert values["step_count"] == 3 and script.calls == 3
        assert "MAX_STEPS" in values["result"]
        assert any("status=max_steps" in line for line in h.lines)

    # MAX_TOOL_RETRIES: the model keeps sending invalid arguments.
    script = Script(call("read_file", nope=1), repeat_last=True)
    async with harness(make_settings(tmp_path / "b", max_tool_retries=2), script) as h:
        values = await h.run()
        assert values["status"] == "max_tool_retries"
        assert values["tool_retries"] == 2
        assert script.calls == 1 + 3  # planner, then the first try and two retries
        assert any("status=max_tool_retries" in line for line in h.lines)


async def test_p01_d05_cost_cap_stops_before_the_exceeding_call_and_refuses_unknown_cost(tmp_path):
    # Each call can cost up to about $0.10 of output; the cap leaves room for one.
    script = Script(call("list_files", path="."), repeat_last=True)
    settings = make_settings(tmp_path / "a", REMOTE_PRICED, max_cost_usd=0.6, max_output_tokens=100)
    async with harness(settings, script) as h:
        values = await h.run()
        assert values["status"] == "cost_cap"
        assert 0 < values["cost"]["usd"] <= 0.6
        sent = script.calls
        assert 1 <= sent < 30  # stopped by the cap, not by MAX_STEPS
        assert values["step_count"] == sent
        # Every call that was sent fitted under the cap in the worst case, so
        # the refused call is the first one that might not have.
        assert "cap is $0.6000" in values["result"]

    # A cap with an unpriced remote endpoint: nothing is sent at all.
    script = Script(text("never"))
    settings = make_settings(tmp_path / "b", REMOTE_UNPRICED, max_cost_usd=5.0)
    async with harness(settings, script) as h:
        values = await h.run()
        assert values["status"] == "cost_unknown"
        assert script.calls == 0
        assert "unknown cost" in values["result"]


async def test_p01_d12_cost_has_three_states_and_unknown_is_never_zero(tmp_path):
    local = Endpoint(base_url="http://localhost:1/v1", model="m", api_key=None, context_window=1000)
    priced = cost_of_call(REMOTE_PRICED, 1000, 500)
    free = cost_of_call(local, 1000, 500)
    unknown = cost_of_call(REMOTE_UNPRICED, 1000, 500)

    assert (priced.state, priced.usd) == ("priced", 1.5)
    assert (free.state, free.usd) == ("local", None)
    assert (unknown.state, unknown.usd) == ("unknown", None)

    assert format_call_cost({"cost_state": "priced", "cost_usd": 1.5}) == "$1.5000"
    assert format_call_cost({"cost_state": "local", "cost_usd": None}) == "local, no charge"
    assert format_call_cost({"cost_state": "unknown", "cost_usd": None}) == "price not set"

    assert format_cost(priced.as_delta()) == "$1.5000"
    assert format_cost(free.as_delta()) == "local, no charge"
    assert "$" not in format_cost(unknown.as_delta())
    assert format_cost(unknown.as_delta()).startswith("unknown")
    mixed = sum_cost(sum_cost(sum_cost(empty_cost(), priced.as_delta()), unknown.as_delta()), free.as_delta())
    assert mixed["usd"] == 1.5 and mixed["unknown_calls"] == 1
    assert format_cost(mixed) == "at least $1.5000 (1 call(s) with price not set)"

    # In a run: the per-call line and the total both say the price is not set.
    script = Script(text("done"))
    async with harness(make_settings(tmp_path, REMOTE_UNPRICED), script) as h:
        values = await h.run()
        assert values["status"] == "done"
        assert values["cost"]["unknown_calls"] == 2 and values["cost"]["usd"] == 0
        model_lines = [line for line in h.lines if line.startswith("[model]")]
        assert len(model_lines) == 2 and all("cost=price not set" in line for line in model_lines)
        total = [line for line in h.lines if line.startswith("[total]")][-1]
        assert "cost=unknown (2 call(s) with price not set)" in total and "$" not in total


async def test_p01_d13_oversized_tool_output_is_truncated_and_read_log_returns_the_full_text(tmp_path):
    import re

    full = "".join(f"line {i:04d}\n" for i in range(400))  # 4000 characters

    def read_the_log(messages):
        notice = tool_returns(messages, "read_file")[-1]
        name = re.search(r'saved as "([^"]+)"', notice).group(1)
        return call("read_log", name=name)

    script = Script(call("read_file", path="big.txt"), read_the_log, text("done"))
    settings = make_settings(tmp_path, tool_output_limit=300)
    async with harness(settings, script) as h:
        h.workspace().joinpath("big.txt").write_text(full, encoding="utf-8", newline="")
        values = await h.run()
        assert values["status"] == "done"

        from app.state import unpack_history

        messages = unpack_history(values["histories"]["executor"])
        shown = tool_returns(messages, "read_file")[0]
        assert shown.startswith(full[:300]) and full[:301] not in shown
        assert "output truncated: showing 300 of 4000 characters" in shown
        name = re.search(r'saved as "([^"]+)"', shown).group(1)
        assert (h.runtime.paths("t1").logs / name).read_bytes().decode("utf-8") == full
        assert tool_returns(messages, "read_log") == [full]
        results = [e.data for e in await h.events() if e.type == "tool_result"]
        # The event carries a short preview for the timeline (Phase 3), never the whole output.
        assert results[0] == {"tool": "read_file", "chars": 4000, "log": name, "preview": full[:600]}


async def test_p01_d15_request_over_the_context_window_is_not_sent(tmp_path):
    # Since Phase 9 one tool output is cut to a quarter of the model's own window, so a single file cannot
    # fill it. Since Phase 12 older turns are summarised at 70% of the window, so a long run does not fill
    # it either. What still can: one turn that is too big by itself, with nothing older to summarise. Here
    # the model reads six files in one reply, and their outputs come back together.
    from pydantic_ai import ModelResponse, ToolCallPart

    names = [f"big{n}.txt" for n in range(6)]
    script = Script(ModelResponse(parts=[ToolCallPart("read_file", {"path": name}) for name in names]),
                    text("never sent"))
    endpoint = Endpoint(base_url="http://127.0.0.1:9/v1", model="m", api_key=None, context_window=3000)
    settings = make_settings(tmp_path, endpoint, max_output_tokens=500, tool_output_limit=100_000)
    async with harness(settings, script) as h:
        for name in names:
            h.workspace().joinpath(name).write_text("x" * 9000, encoding="utf-8")
        values = await h.run()
        assert values["status"] == "context_full"
        # The planner's call and the executor's first call went out; the request that
        # would have gone over the window did not, and nothing after it.
        assert script.calls == values["step_count"] == 2
        from app.state import unpack_history

        shown = tool_returns(unpack_history(values["histories"]["executor"]), "read_file")
        assert len(shown) == len(names)
        assert all("output truncated: showing 2250 of 9000 characters" in out for out in shown)
        assert "exceed the context limit of 2500" in values["result"]
        assert len(script.executor) == 1  # the rest of the script was never asked for
        assert any("status=context_full" in line for line in h.lines)
        # Nothing was summarised: there was no older turn to summarise, and no call was spent trying.
        assert not [e for e in await h.events() if e.type == "compaction"]


def test_plan_is_parsed_from_plain_text():
    import pytest
    from pydantic_ai import ModelRetry

    from app.agents.coding import parse_plan

    assert parse_plan("Here is the plan:\n1. Create hello.py\n2) Add hello()\n- check it\n").steps == [
        "Create hello.py", "Add hello()", "check it"]
    assert parse_plan("create the file\nadd the function").steps == ["create the file", "add the function"]
    with pytest.raises(ModelRetry):
        parse_plan("  \n ")


async def test_planner_that_never_gives_a_plan_ends_the_run_with_a_status(tmp_path):
    from pydantic_ai.models.function import FunctionModel

    from app.main import open_runtime, run_thread

    async def blank(messages, info):
        yield "   "

    model = FunctionModel(stream_function=blank)
    async with open_runtime(make_settings(tmp_path, max_tool_retries=2), model=model) as (rt, graph):
        values = await run_thread(rt, graph, "t1", task="anything")
    assert values["status"] == "max_tool_retries" and values["step_count"] == 3
