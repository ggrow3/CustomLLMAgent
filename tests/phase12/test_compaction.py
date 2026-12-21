"""Summarisation of older turns (`phase-12.md` P12-D01 to D04)."""

from __future__ import annotations

from app.costview import breakdown
from app.middleware.compaction import THRESHOLD, key_facts, transcript
from app.state import unpack_history
from tests.conftest import approve_all, call, harness, make_settings, text, untrusted_extras
from tests.phase12.support import (
    FACTS, PRICED, SMALL, WINDOW, SummaryScript, lookup_extras, lookups, note_extras, of, parts_raw, raw,
    summary_text,
)

ALL = ("invoice", "server", "file", "limit", "owner", "retry")


async def _long_run(tmp_path, script, endpoint=SMALL, **extras):
    settings = make_settings(tmp_path, endpoint, max_steps=40)
    async with harness(settings, script, **{**lookup_extras(), **extras}) as h:
        values = await h.run(task="read every record and report", approver=approve_all([]))
        return h, values, await h.events(), (await h.state()).values


async def test_p12_d01_summarisation_triggers_at_70_percent_of_the_window_and_index_0_is_byte_identical(tmp_path):
    script = SummaryScript(*lookups(*ALL), text("all read"), text("reported"), repeat_last=False)
    h, values, events, state = await _long_run(tmp_path, script)
    assert values["status"] == "done"

    marks = [m for m in of(events, "compaction") if m["compacted"]]
    assert marks, "the conversation outgrew 70% of the window, so it must have been summarised"
    first = marks[0]
    assert first["window"] == WINDOW and first["threshold"] == THRESHOLD == 0.70
    assert first["tokens_before"] > WINDOW * 0.70 > first["tokens_after"]
    # The command line says so too.
    assert any(line.startswith("[summary] executor:") and "the first message is unchanged" in line
               for line in h.lines)

    # It did not happen earlier: every request before the first summary was at or under 70% of the window.
    first_id = next(e.id for e in events if e.type == "compaction")
    before = [e.data for e in events if e.type == "model_call" and e.id < first_id and e.data["role"] == "executor"]
    assert before and all(c["context_tokens"] <= WINDOW * 0.70 for c in before)
    # And the request that crossed the line was sent summarised, not at full size.
    after = [e.data for e in events if e.type == "model_call" and e.id > first_id and e.data["role"] == "executor"]
    assert after[0]["context_tokens"] == first["tokens_after"]

    # Index 0 is the same bytes in every executor request, before and after the summary: the system prompt,
    # the context message and the task, in that order, and the same tool schemas.
    requests = [messages for role, messages in script.requests if role == "executor"]
    summarised = [m for m in requests if summary_text(m)]
    plain = [m for m in requests if not summary_text(m)]
    assert plain and summarised
    head = parts_raw(plain[0][0])
    assert len(head) >= 2 and all(parts_raw(m[0])[:len(head)] == head for m in requests)
    # The summary comes after those parts and nothing comes before them.
    assert parts_raw(summarised[0][0])[len(head)].startswith(b'{"content":"[Summary of the earlier turns')
    schemas = {repr([(t.name, t.description, t.parameters_json_schema) for t in info.function_tools])
               for info in script.infos if info.function_tools}
    assert len(schemas) == 1
    # The stored conversation starts with those bytes too, followed by the summary.
    stored = unpack_history(state["histories"]["executor"])
    assert parts_raw(stored[0])[:len(head)] == head
    assert summary_text(stored[:2]) and len(stored) < len(plain[-1]) + 4


async def test_p12_d01_the_first_message_is_passed_through_untouched_and_nothing_happens_below_the_threshold():
    from pydantic_ai.messages import ModelRequest, ModelResponse, SystemPromptPart, TextPart, UserPromptPart

    from app.llm_factory import estimate_tokens
    from app.middleware.compaction import compact

    def turn(i: int) -> list:
        return [ModelResponse(parts=[TextPart(f"step {i}: " + "x" * 2400)]),
                ModelRequest(parts=[UserPromptPart(f"go on {i}")])]

    head = ModelRequest(parts=[SystemPromptPart("You are the executor."), UserPromptPart("Context: none.\nTask: go")])
    messages = [head, *[m for i in range(8) for m in turn(i)]]  # about 6,400 tokens
    before = raw(head)
    asked: list[str] = []

    async def summarise(older: str) -> str:
        asked.append(older)
        return "Steps 0 to 5 were done."

    # 70% of 10,000 is 7,000: under it, nothing is looked at and the summariser is not called.
    same, outcome = await compact(messages, window=10_000, summarise=summarise, estimate=estimate_tokens)
    assert same is messages and outcome is None and not asked
    # 70% of 9,000 is 6,300: over it, the older turns are summarised.
    assert 6_300 < estimate_tokens(messages) <= 7_000
    shorter, outcome = await compact(messages, window=9_000, summarise=summarise, estimate=estimate_tokens)
    assert outcome.compacted and len(asked) == 1 and len(shorter) < len(messages)
    assert shorter[0] is head and raw(shorter[0]) == before  # the same object, the same bytes
    assert summary_text(shorter[1:2])
    assert shorter[2:] == messages[-len(shorter[2:]):] and shorter[2].kind == "response"  # the recent turns, as they were


async def test_p12_d02_summarisation_never_clears_the_taint_and_a_tainted_thread_is_still_gated(tmp_path):
    script = SummaryScript(
        call("fetch_untrusted", url="https://example.com/page"), *lookups(*ALL),
        call("write_file", path="out.txt", content="x"), text("written"), text("reported"))
    asked: list[dict] = []
    settings = make_settings(tmp_path, SMALL, max_steps=40)
    async with harness(settings, script, extra_tools=[*untrusted_extras()["extra_tools"],
                                                      *lookup_extras()["extra_tools"]],
                       extra_tool_kinds={"fetch_untrusted": "read", "lookup": "read"}) as h:
        values = await h.run(task="read the page and the records, then write", approver=approve_all(asked))
        events, state = await h.events(), (await h.state()).values

    assert values["status"] == "done"
    marks = [m for m in of(events, "compaction") if m["compacted"]]
    assert marks and marks[0]["untrusted"] is True  # the untrusted page was among the summarised turns
    # The flag is still set, with its source, after the summary.
    assert state["tainted_by_untrusted"] is True
    assert [(s["kind"], s["ref"]) for s in state["taint_sources"]] == [("web", "https://example.com/page")]
    # The write came after the summary and was gated because of the taint.
    summary_id = next(e.id for e in events if e.type == "compaction")
    gate = next(e for e in events if e.type == "approval_request")
    assert gate.id > summary_id
    assert asked[0]["tool"] == "write_file" and "taint" in asked[0]["reasons"]
    # The summary of turns that held untrusted text is itself marked untrusted for the model.
    stored = unpack_history(state["histories"]["executor"])
    assert "<untrusted_source" in summary_text(stored)
    # The page's own text is gone from the conversation; what replaced it cannot open or close the wrapper.
    assert summary_text(stored).count("</untrusted_source>") == 1


async def test_p12_d03_key_facts_of_a_fixture_conversation_survive_summarisation_unchanged(tmp_path):
    def sloppy(older: str) -> str:
        # A summariser that rounds a number, drops a path and renames a person.
        return ("Records were read. Invoice INV-2291 totals about 4,300 EUR, due mid March. "
                "The staging server is at https://staging.example.org/api/v2 on port 8443. "
                "An export with about 18 thousand rows was written. Uploads are limited to 250 MB. "
                "The billing module is owned by I. Okafor.")

    script = SummaryScript(*lookups(*ALL), text("all read"), text("reported"), summary=sloppy)
    h, values, events, state = await _long_run(tmp_path, script)
    assert values["status"] == "done"
    mark = next(m for m in of(events, "compaction") if m["compacted"])
    assert mark["facts_restored"] > 0

    stored = unpack_history(state["histories"]["executor"])
    summary = summary_text(stored)
    older = script.summarised[0]
    summarised_keys = [key for key, fact in FACTS.items() if fact in older]
    assert len(summarised_keys) >= 3
    # Every key fact of the summarised turns is in the conversation word for word, whatever the summariser did.
    for key in summarised_keys:
        for fact in key_facts(FACTS[key]):
            assert fact in summary, (key, fact)
    for exact in ("4,317.50 EUR", "2026-03-14", '"Marta Reyes"', "reports/q3_summary.csv", "18,204 rows",
                  "`MAX_UPLOAD_MB`", "config/limits.toml", '"Ines Okafor"', "7.4.1"):
        if any(exact in FACTS[key] for key in summarised_keys):
            assert exact in summary, exact
    # The turns that were not summarised are still there as they were.
    kept = [k for k in ALL if k not in summarised_keys]
    assert kept and all(FACTS[k] in transcript(stored) for k in kept)


async def test_p12_d03_a_refused_or_empty_summary_is_not_used_and_the_turns_stay(tmp_path):
    script = SummaryScript(*lookups(*ALL[:5]), text("all read"), text("reported"),
                           summary=lambda older: "I can't help with that.")
    h, values, events, state = await _long_run(tmp_path, script)
    marks = of(events, "compaction")
    assert marks and not any(m["compacted"] for m in marks)
    assert "no usable summary" in marks[0]["reason"]
    stored = transcript(unpack_history(state["histories"]["executor"]))
    assert summary_text(unpack_history(state["histories"]["executor"])) is None
    assert all(FACTS[k] in stored for k in ALL[:5])


async def test_p12_d04_the_summarisers_own_model_calls_appear_in_the_cost_breakdown(tmp_path):
    script = SummaryScript(*lookups(*ALL), text("all read"), text("reported"))
    h, values, events, state = await _long_run(tmp_path, script, endpoint=PRICED)
    calls = [c for c in of(events, "model_call") if c["role"] == "summariser"]
    assert calls and all(c["cost_state"] == "priced" and c["cost_usd"] > 0 for c in calls)
    assert calls[0]["model"] == PRICED.model and calls[0]["call"]
    # The compaction marker points at the call that wrote the summary.
    assert next(m for m in of(events, "compaction") if m["compacted"])["call"] == calls[0]["call"]

    view = breakdown(events)
    row = next(r for r in view["by_role"] if r["key"] == "summariser")
    assert row["calls"] == len(calls)
    assert abs(row["usd"] - sum(c["cost_usd"] for c in calls)) < 1e-9
    # The thread's total includes them: the state and the record of calls agree.
    assert abs(state["cost"]["usd"] - view["total"]["usd"]) < 1e-9
    assert abs(view["total"]["usd"] - sum(c["cost_usd"] for c in of(events, "model_call"))) < 1e-9
    # A summary call counts as a step, like every other model call.
    assert state["step_count"] == len([c for c in of(events, "model_call") if c["role"] != "reflector"])


async def test_p12_d01_on_a_small_window_summarisation_is_judged_on_the_request_as_it_is_sent(tmp_path):
    """A retry message is stored short and sent longer. On a 4,096-token window that difference is most of
    the room between 70% and the limit, so the threshold must be judged on what the model is sent."""
    from app.config import Endpoint

    window = 4096
    tiny = Endpoint(base_url="http://127.0.0.1:9/v1", model="tiny", api_key=None, context_window=window)
    settings = make_settings(tmp_path, tiny, max_steps=80, max_output_tokens=1024, max_tool_retries=8)
    # A weak model: now and then it writes a tool call as text, which is sent back to it as a retry.
    as_text = text('{"name": "note", "parameters": {"n": 0}}')
    steps: list = []
    for i in range(12):
        steps.append(call("note", n=i))
        if i % 3 == 0:
            steps.append(as_text)
    script = SummaryScript(*steps, text("all read"), text("reported"),
                           summary=lambda older: "Earlier records were read; nothing notable.")
    async with harness(settings, script, **note_extras()) as h:
        values = await h.run(task="read the records", approver=approve_all([]))
        events = await h.events()
    # The run stayed within its context: it was never ended for being full.
    assert values["status"] == "done", values.get("error")
    sent = [messages for role, messages in script.requests if role == "executor"]
    assert any(part.part_kind == "user-prompt" and "retry" in str(part.content).lower()
               for messages in sent for message in messages[1:] for part in message.parts), "a retry was sent"

    marks = [e for e in events if e.type == "compaction" and e.data["compacted"]]
    assert len(marks) >= 2
    limit = window - 1024
    calls = [e for e in events if e.type == "model_call" and e.data["role"] == "executor"]
    assert all(c.data["context_tokens"] <= limit for c in calls)
    for mark in marks:
        before = [c for c in calls if c.id < mark.id]
        after = [c for c in calls if c.id > mark.id]
        # What the hook measured is what the guard then measured for the same request: one size, not two.
        assert after[0].data["context_tokens"] == mark.data["tokens_after"]
        assert mark.data["tokens_before"] > window * THRESHOLD
        # And it was the first request to cross the line: the one before it was under it.
        assert before[-1].data["context_tokens"] <= window * THRESHOLD
