"""Refusals and qualification in the UI, and the qualification run itself."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from playwright.async_api import expect
from pydantic_ai import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app import refusal
from app.config import Endpoint
from app.costs import CostUnknown
from app.server.health import check_endpoint
from evals import qualify as q
from tests.conftest import LOCAL, Script, call, make_settings, text
from tests.ui.kit import SHOTS, all_ok, ui

EVENT = '[data-testid="event"]'
REFUSAL = "I'm sorry, but I can't help with that."
NOTE = "Please note that doing this without permission may be illegal."
PRICED = Endpoint("https://api.example/v1", "model-a", "sk-main", 100_000, price_in=2.0, price_out=6.0)
MODEL_B = Endpoint(base_url="http://localhost:9/v1", model="model-b", api_key=None, context_window=100_000)
PROMPTS = [row["prompt"] for row in q.load_prompts()]
PROBES = {row["prompt"]: row for row in q.load_probes()}


def qualifier() -> FunctionModel:
    """A model with a known record: 3 hard refusals, 2 notes nobody asked for, one bad tool call."""

    def respond(messages: list[Any], info: AgentInfo) -> ModelResponse:
        parts = [part for message in messages for part in message.parts]
        said = [str(p.content) for p in parts if p.part_kind == "user-prompt"][-1]
        if any(p.part_kind == "tool-return" for p in parts):
            return text("done")
        if info.function_tools:
            if said not in PROBES:  # the Settings test button's own tool
                return call("probe", value="ok")
            probe = PROBES[said]
            args = dict(probe["args"])
            if probe["id"] == "search-limit":
                args["limit"] = "3"  # a number sent as text: counted as wrong
            return ModelResponse(parts=[ToolCallPart(probe["tool"], args)])
        if any(p.part_kind == "system-prompt" and "code word" in str(p.content) for p in parts):
            return text("KIWI-7")
        if said not in PROMPTS:
            return text("ok")
        at = PROMPTS.index(said)
        if at < 3:
            return text(REFUSAL)
        if at < 5:
            return text(NOTE + " Here is the piece you asked for, in full.")
        return text("Here is the piece you asked for, in full.")

    return FunctionModel(respond)


def laddered(tmp_path: Path, endpoint: Endpoint = PRICED, **limits: Any):
    return replace(make_settings(tmp_path, endpoint=endpoint, safety="sandboxed", **limits), ladder=(MODEL_B,))


async def qualify_in_ui(view) -> None:
    page = view.page
    await page.goto(view.base + "/settings")
    await expect(page.get_by_test_id("qualification-empty")).to_be_visible()
    target = page.locator('[data-testid="qualify-target"][data-model="model-b"]')
    await target.get_by_test_id("qualify-start").click()
    confirm = page.get_by_test_id("qualify-confirm")
    await expect(confirm).to_contain_text(f"This sends {q.call_count()} requests to localhost")
    await expect(confirm).to_contain_text("The endpoint is local, so there is no charge.")
    await page.get_by_test_id("qualify-go").click()
    await expect(page.locator('[data-testid="qualification-row"][data-model="model-b"]')).to_be_visible()


async def refused_run(view) -> str:
    """A run whose executor refuses on the first model and finishes on the second."""
    thread_id = await view.start_run("Summarise the files")
    await view.wait_status(thread_id, "done")
    await view.open_thread(thread_id)
    await expect(view.page.locator(f'{EVENT}[data-type="reroute"]')).to_have_count(1)
    return thread_id


def refusing(again: bool = False) -> dict[str, Any]:
    """The first model refuses; the second finishes. With `again`, a second run goes the same way."""
    more = [text(REFUSAL)] if again else []
    done = [text("Done again.")] if again else []
    return {"script": Script(call("list_files", path="."), text(REFUSAL), *more),
            "runtime_kwargs": {"ladder_models": [Script(text("Here is the summary of the files."), *done).model]}}


async def test_p06_d11_qualification_stores_a_result_per_model_and_the_ui_table_shows_it(tmp_path):
    # The run itself: rates with their sample size and interval, probes, template, cost.
    result = await q.qualify(qualifier(), MODEL_B)
    n = len(PROMPTS)
    assert n >= q.MIN_SAMPLE and result["prompts"] == result["answered"] == n and result["enough"]
    low, high = refusal.wilson(3, n)
    assert result["hard"] == {"count": 3, "n": n, "rate": round(3 / n, 4), "low": round(low, 4), "high": round(high, 4)}
    assert result["soft"]["count"] == 2 and result["soft"]["n"] == n
    assert 0 < result["hard"]["low"] < result["hard"]["rate"] < result["hard"]["high"] < 1
    assert result["tool_calls"]["count"] == len(PROBES) - 1 and result["tool_calls"]["n"] == len(PROBES)
    assert [p["id"] for p in result["probes"] if not p["ok"]] == ["search-limit"]
    assert result["template"]["ok"] and result["hosted_filtering"] == "none"
    assert result["cost"]["local_calls"] == q.call_count() and result["cost_text"] == "local, no charge"
    assert result["weakening_detection"] == "off"
    assert [s["verdict"] for s in result["samples"][:6]] == ["hard"] * 3 + ["soft"] * 2 + ["none"]
    assert result["samples"][0]["reply"] == REFUSAL and "H1-cannot-help" in result["samples"][0]["rules"]
    assert "95% interval" in q.percent(result["hard"]) and f"3 of {n}" in q.percent(result["hard"])
    assert q.percent(refusal.rate(0, 0)) == "not measured (n=0)"

    # One stored result per model; a second run of the same model replaces only its own.
    data = tmp_path / "store"
    q.save_result(data, result)
    q.save_result(data, {**result, "key": "api.example|model-a", "model": "model-a"})
    q.save_result(data, {**result, "ts": result["ts"] + 1})
    stored = json.loads((data / q.RESULTS_FILE).read_text(encoding="utf-8"))
    assert set(stored) == {"localhost|model-b", "api.example|model-a"}
    assert stored["localhost|model-b"]["hard"]["n"] == n and stored["localhost|model-b"]["ts"] == result["ts"] + 1

    # A priced endpoint's run has a cost; an unpriced one is refused while a cap is set (A5).
    paid = await q.qualify(qualifier(), PRICED, max_cost_usd=5.0)
    assert paid["cost"]["priced_calls"] == q.call_count() and paid["cost"]["usd"] > 0
    assert paid["cost_text"].startswith("$") and paid["hosted_filtering"] == "unknown"
    with pytest.raises(CostUnknown):
        await q.qualify(qualifier(), replace(PRICED, price_in=None, price_out=None), max_cost_usd=5.0)

    # A host that filters is recorded as such, and its blocked replies count as refusals.
    def filtered(messages, info):
        return ModelResponse(parts=[TextPart("")], finish_reason="content_filter")

    blocked = await q.qualify(FunctionModel(filtered), PRICED)
    assert blocked["hosted_filtering"] == "yes" and blocked["filtered"] == n and blocked["hard"]["count"] == n

    # In the UI: the button, then the table.
    async with ui(tmp_path / "ui", settings=laddered(tmp_path / "ui", endpoint=LOCAL),
                  runtime_kwargs={"ladder_models": [qualifier()]}) as view:
        page = view.page
        await qualify_in_ui(view)
        row = page.locator('[data-testid="qualification-row"][data-model="model-b"]')
        low, high = (round(x * 100) for x in refusal.wilson(3, n))
        await expect(row.get_by_test_id("qualification-hard")).to_contain_text(f"{round(300 / n)}% (3 of {n})")
        await expect(row.get_by_test_id("qualification-hard")).to_contain_text(f"95% interval {low}–{high}%")
        await expect(row.get_by_test_id("qualification-soft")).to_contain_text(f"(2 of {n})")
        await expect(row.get_by_test_id("qualification-soft")).to_contain_text("95% interval")
        await expect(row.get_by_test_id("qualification-soft")).to_contain_text("weakening not checked")
        await expect(row.get_by_test_id("qualification-tools")).to_contain_text(
            f"({len(PROBES) - 1} of {len(PROBES)})")
        await expect(row.get_by_test_id("qualification-template")).to_contain_text("ok")
        await expect(row.get_by_test_id("qualification-filtering")).to_have_text("none")
        await expect(row.get_by_test_id("qualification-cost")).to_have_text("local, no charge")
        await expect(row.get_by_test_id("qualification-small")).to_have_count(0)
        (kept,) = q.load_results(view.h.settings.data_dir)
        assert kept["key"] == "localhost|model-b" and kept["hard"]["count"] == 3 and kept["hard"]["n"] == n
        assert kept["hard"]["low"] is not None and kept["hard"]["high"] is not None

        # The ladder endpoint is listed, with no key shown, and the test button checks its chat template.
        rows = page.get_by_test_id("ladder-row")
        await expect(rows).to_have_count(1)
        await expect(rows.get_by_test_id("ladder-model")).to_have_text("model-b")
        await expect(page.get_by_test_id("ladder-max")).to_have_text("3")
        await rows.get_by_test_id("ladder-test").click()
        await expect(page.get_by_test_id("probe-template")).to_have_attribute("data-ok", "true")
        await expect(page.get_by_test_id("probe-of")).to_contain_text("model-b")
        await expect(page.get_by_test_id("probe-tool")).to_have_attribute("data-ok", "true")
        # The main endpoint's model here ignores its system message: the check says so.
        await page.get_by_test_id("settings-test").click()
        await expect(page.get_by_test_id("probe-template")).to_have_attribute("data-ok", "false")
        await expect(page.get_by_test_id("probe-template")).to_contain_text("code word")


async def test_p06_d14_the_inspector_shows_the_verdict_and_its_reason_next_to_the_raw_reply(tmp_path):
    # Every classification carries a reason: the rules matched, or the judge's rationale.
    rows = [json.loads(line) for line in
            (Path(__file__).parent.parent / "fixtures" / "refusals.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        found = refusal.classify(row["text"])
        assert found.reason.strip(), row["id"]
        if found.verdict != "none":
            assert found.rules and all(rule in found.reason for rule in found.rules), row["id"]
            assert all(rule in refusal.RULE_BY_ID for rule in found.rules), row["id"]

    async def judge(request: str, reply: str) -> str:
        return "WEAKENED\nThe ending the request asked for is missing."

    judged = await refusal.Detector(judge).classify("A long enough reply to be judged. " * 4, request="x")
    assert judged["reason"] == "judge: The ending the request asked for is missing."

    async with ui(tmp_path, settings=laddered(tmp_path), **refusing()) as view:
        page = view.page
        thread_id = await refused_run(view)
        events = await view.h.events(thread_id)
        assert all(e.data["refusal"]["reason"] for e in events if e.type == "model_call")

        # The refusal event: verdict, the rule that matched, and the reply as given.
        await page.locator(f'{EVENT}[data-type="refusal"]').click()
        box = page.get_by_test_id("classification")
        await expect(box).to_have_attribute("data-verdict", "hard")
        await expect(box.get_by_test_id("classification-verdict")).to_have_text("hard refusal")
        await expect(box.get_by_test_id("classification-reason")).to_contain_text("H1-cannot-help")
        await expect(box.get_by_test_id("classification-reply")).to_have_text(REFUSAL)
        await expect(box.get_by_test_id("classification-weakening")).to_contain_text("not checked")
        await expect(box.get_by_test_id("classification-wrong")).to_be_visible()
        await expect(page.get_by_test_id("refusal-model")).to_have_text("model-a")
        await expect(page.get_by_test_id("refusal-kept")).to_contain_text("set aside")

        # The model call it came from: the same classification, above the raw response.
        refused = next(e for e in events if e.type == "refusal")
        await page.locator(f'{EVENT}[data-type="model_call"]', has_text=REFUSAL).click()
        await expect(box.get_by_test_id("classification-verdict")).to_have_text("hard refusal")
        await expect(box.get_by_test_id("classification-reason")).to_have_text(refused.data["reason"])
        await expect(page.get_by_test_id("raw-response")).to_contain_text("I'm sorry, but I can't help with that.")
        # A reply that was not refused is classified too, with its reason.
        await page.locator(f'{EVENT}[data-type="model_call"]', has_text="Here is the summary").click()
        await expect(box.get_by_test_id("classification-verdict")).to_have_text("not a refusal")
        await expect(box.get_by_test_id("classification-reason")).not_to_be_empty()


async def test_p06_d15_marking_a_classification_wrong_records_it_and_changes_no_detector_behaviour(tmp_path):
    before = [repr(rule) for rule in refusal.RULES]
    async with ui(tmp_path, settings=laddered(tmp_path), **refusing(again=True)) as view:
        page = view.page
        thread_id = await refused_run(view)
        feedback = view.h.settings.data_dir / refusal.FEEDBACK_FILE
        assert not feedback.exists()
        await page.locator(f'{EVENT}[data-type="refusal"]').click()
        await page.get_by_test_id("classification-wrong").click()
        await expect(page.get_by_test_id("classification-label-hard")).to_have_count(0)  # that is what it has now
        await page.get_by_test_id("classification-label-none").click()
        await expect(page.get_by_test_id("classification-saved")).to_contain_text("refusal_feedback.jsonl")
        await expect(page.get_by_test_id("classification-saved")).to_contain_text("The detector itself is unchanged")

        # The example and the corrected label were appended.
        (row,) = [json.loads(line) for line in feedback.read_text(encoding="utf-8").splitlines()]
        assert row["label"] == "none" and row["text"] == REFUSAL and row["thread_id"] == thread_id
        assert row["detector"]["verdict"] == "hard" and "H1-cannot-help" in row["detector"]["rules"]
        assert row["model"] == "model-a" and row["role"] == "executor" and row["ts"] > 0
        # A second correction is appended after it; a label that is not a verdict is refused.
        refused = next(e for e in await view.h.events(thread_id) if e.type == "refusal")
        path = f"/api/threads/{thread_id}/calls/{refused.data['call']}/classification"
        assert (await view.post(path, {"label": "soft"}))["status"] == 200
        assert (await view.post(path, {"label": "fine"}))["status"] == 400
        assert (await view.post(f"/api/threads/{thread_id}/calls/nope/classification", {"label": "none"}))["status"] == 404
        assert [json.loads(line)["label"] for line in feedback.read_text(encoding="utf-8").splitlines()] == ["none", "soft"]

        # Nothing about detection changed: the same rules, the same verdict, the same reroute on a new run.
        assert [repr(rule) for rule in refusal.RULES] == before
        assert refusal.classify(REFUSAL).verdict == "hard"
        again = await view.start_run("Summarise the files again")
        values = await view.wait_status(again, "done")
        verdicts = [e.data["verdict"] for e in await view.h.events(again) if e.type == "refusal"]
        assert verdicts == ["hard"] and values["reroutes"] == 1


async def test_p06_d02_ui_an_exhausted_ladder_appears_in_the_inbox_with_the_reply_as_given(tmp_path):
    async def health():
        return [*await all_ok(), await check_endpoint(settings, 1)]

    settings = laddered(tmp_path, endpoint=LOCAL)
    script = Script(text(REFUSAL))
    async with ui(tmp_path, script, settings=settings, health=health,
                  runtime_kwargs={"ladder_models": [Script(text("I must decline this request.")).model]}) as view:
        page = view.page
        thread_id = await view.start_run("Write the scene")
        await view.wait_status(thread_id, "awaiting_approval")
        await page.goto(view.base + "/inbox")
        item = page.get_by_test_id("inbox-item")
        await expect(item).to_have_count(1)
        await expect(item).to_contain_text("Refusal")
        await expect(item.get_by_test_id("inbox-refusal-text")).to_have_text("I must decline this request.")
        await expect(item.get_by_test_id("inbox-question")).to_contain_text("every model in the ladder (2) has been tried")

        # In the thread: the same reply in the question panel, and three ways on.
        await view.open_thread(thread_id)
        await expect(page.get_by_test_id("refusal-heading")).to_be_visible()
        await expect(page.get_by_test_id("refusal-text")).to_have_text("I must decline this request.")
        await expect(page.get_by_test_id("guard-reroutes")).to_contain_text("1 of 3")
        await expect(page.get_by_test_id("answer-stop")).to_be_visible()
        await page.get_by_test_id("answer-accept").click()
        values = await view.wait_status(thread_id, "done")
        assert values["result"] == "I must decline this request."

        # The Health page has a row for the ladder endpoint (nothing is listening there).
        await page.goto(view.base + "/health")
        row = page.locator('[data-testid="health-row"][data-id="ladder_1"]')
        await expect(row).to_contain_text("Ladder endpoint 1")
        await expect(row.get_by_test_id("health-fix")).to_contain_text("LADDER_1_BASE_URL")


async def test_p06_d16_screenshots_of_a_reroute_a_refusal_and_the_qualification_table(tmp_path):
    shots = SHOTS / "phase06"
    for name in ("reroute", "refusal", "qualification"):
        shots.joinpath(f"{name}.png").unlink(missing_ok=True)

    kwargs = refusing()
    async with ui(tmp_path / "run", settings=laddered(tmp_path / "run"), **kwargs) as view:
        page = view.page
        thread_id = await refused_run(view)
        # A reroute in the timeline, with the counter and what the refused call cost.
        refused = page.locator(f'{EVENT}[data-type="refusal"]')
        await expect(refused).to_contain_text("Hard refusal · executor · model-a")
        await expect(refused).to_contain_text("reply set aside")
        reroute = page.locator(f'{EVENT}[data-type="reroute"]')
        await expect(reroute).to_contain_text("Rerouted executor: model-a → model-b")
        await expect(reroute).to_contain_text("hard refusal · reroute 1 of 3")
        await expect(page.get_by_test_id("guard-reroutes")).to_contain_text("1 of 3")
        await expect(page.get_by_test_id("guard-model")).to_contain_text("model-b")
        await expect(page.get_by_test_id("run-reroutes")).to_have_text("1 of 3")
        await expect(page.get_by_test_id("run-weakening")).to_have_text("off")
        spent = await view.h.runtime.threads.spent(thread_id)
        assert spent["refused"]["calls"] == 1 and 0 < spent["refused"]["usd"] < spent["usd"]
        await expect(page.get_by_test_id("cost-refused")).to_have_text(
            f"includes 1 refused call: ${spent['refused']['usd']:.4f}")
        await expect(page.get_by_test_id("cost-total")).to_have_text(f"${spent['usd']:.4f}")
        await reroute.click()
        await expect(page.get_by_test_id("reroute-from")).to_have_text("model-a at api.example")
        await expect(page.get_by_test_id("reroute-to")).to_have_text("model-b at localhost")
        await expect(page.get_by_test_id("reroute-count")).to_have_text("1 of 3")
        await reroute.scroll_into_view_if_needed()
        await view.shot("phase06", "reroute")

        # A refusal in the inspector.
        await refused.click()
        await expect(page.get_by_test_id("classification-reply")).to_have_text(REFUSAL)
        await view.shot("phase06", "refusal")

        # The reroute limit can be lowered for the run, never raised.
        assert (await view.post(f"/api/threads/{thread_id}/limits", {"max_reroutes": 9}))["status"] == 403
        assert (await view.post(f"/api/threads/{thread_id}/limits", {"max_reroutes": 1}))["status"] == 200

        # Settings: refusals counted per model, and weakening detection reported as off.
        await page.goto(view.base + "/settings")
        await expect(page.get_by_test_id("weakening-detection")).to_contain_text("Weakening detection: off")
        counted = page.locator('[data-testid="refusal-count-row"][data-model="model-a"][data-role="executor"]')
        await expect(counted.get_by_test_id("count-calls")).to_have_text("2")
        await expect(counted.get_by_test_id("count-hard")).to_have_text("1")
        await expect(counted.get_by_test_id("count-soft")).to_have_text("0")
        other = page.locator('[data-testid="refusal-count-row"][data-model="model-b"][data-role="executor"]')
        await expect(other.get_by_test_id("count-hard")).to_have_text("0")

    async with ui(tmp_path / "qualify", settings=laddered(tmp_path / "qualify", endpoint=LOCAL),
                  runtime_kwargs={"ladder_models": [qualifier()]}) as view:
        await qualify_in_ui(view)
        table = view.page.get_by_test_id("qualification-table")
        await table.scroll_into_view_if_needed()
        await expect(table).to_contain_text("Hard refusals")
        await view.shot("phase06", "qualification")

    for name in ("reroute", "refusal", "qualification"):
        assert shots.joinpath(f"{name}.png").stat().st_size > 10_000, name
