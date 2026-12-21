"""Phase 12 in the browser: the context bar, the link to a run's trace, and the Evals page."""

from __future__ import annotations

import dataclasses
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from playwright.async_api import expect
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.direct import model_request
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from app.config import Endpoint, Limits
from app.llm_factory import Budget, GuardedModel
from app.mixes import resolve_mix
from app.telemetry import Telemetry
from evals import mixeval
from evals import qualify as q
from tests.conftest import Script, call, make_settings, text
from tests.phase09.support import cloud, local, one_mix, same, write_mixes
from tests.phase12.support import SMALL, WINDOW, EvalModel, SummaryScript, lookup_extras, lookups, of, write_prompts
from tests.phase12.test_variants import VariantModel, _variants
from tests.ui.kit import ui

EVENT = '[data-testid="event"]'


class LocalPhoenix:
    """A stand-in for the Phoenix container on this machine: takes traces, answers the health check,
    and serves a page for a trace it has received."""

    def __init__(self) -> None:
        posts = self.posts = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status: int, body: bytes, kind: str) -> None:
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                posts.append((self.path, self.rfile.read(int(self.headers.get("content-length") or 0))))
                self._send(200, b"", "application/x-protobuf")

            def do_GET(self):
                found = re.fullmatch(r"/redirects/traces/([0-9a-f]{32})", self.path)
                if self.path == "/healthz":
                    self._send(200, b"OK", "text/plain")
                elif found:
                    page = f"<title>Trace</title><h1 id='trace'>{found.group(1)}</h1>"
                    self._send(200, page.encode(), "text/html")
                else:
                    self._send(404, b"", "text/plain")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


async def test_p12_d01_ui_the_context_bar_marks_where_summarisation_happened(tmp_path):
    keys = ("invoice", "server", "file", "limit", "owner", "retry")
    script = SummaryScript(*lookups(*keys), text("all read"), text("reported"), repeat_last=False)
    settings = make_settings(tmp_path, SMALL, safety="sandboxed", max_steps=40)
    async with ui(tmp_path, script, settings=settings, runtime_kwargs=lookup_extras()) as view:
        page = view.page
        thread_id = await view.start_run("read every record and report")
        await view.wait_status(thread_id, "done", timeout=60)
        events = await view.h.events(thread_id)
        marks = [m for m in of(events, "compaction") if m["compacted"]]
        calls = [c for c in of(events, "model_call") if c["role"] != "summariser"]
        assert marks

        await view.open_thread(thread_id)
        bar = page.get_by_test_id("context-bar")
        await expect(bar).to_be_visible()
        # One column per model call, at the height of its share of the window.
        await expect(page.get_by_test_id("context-call")).to_have_count(len(calls))
        last = calls[-1]["context_tokens"] / WINDOW
        await expect(bar).to_have_attribute("data-fraction", f"{last:.4f}")
        await expect(page.get_by_test_id("context-now")).to_have_text(f"{round(last * 100)}%")
        await expect(bar).to_contain_text(f"of {WINDOW:,} tokens")
        # A marker where each summarisation happened, with what it did.
        await expect(bar).to_have_attribute("data-summaries", str(len(marks)))
        markers = page.get_by_test_id("context-marker")
        await expect(markers).to_have_count(len(marks))
        await expect(markers.first).to_have_attribute("data-before", str(marks[0]["tokens_before"]))
        await expect(markers.first).to_have_attribute("data-after", str(marks[0]["tokens_after"]))
        await expect(page.get_by_test_id("context-summaries")).to_contain_text(f"summarised {len(marks)} time")
        # The marker stands between the call that crossed 70% and the smaller one after it.
        heights = [float(await c.get_attribute("data-fraction")) for c in await page.get_by_test_id("context-call").all()]
        assert max(heights) <= 0.7 + 1e-9, "no request was sent above the line"
        # The same facts as a table, and on hover.
        await page.get_by_test_id("context-table-toggle").click()
        await expect(page.get_by_test_id("context-table").locator("tbody tr")).to_have_count(len(marks))
        await expect(page.get_by_test_id("context-table")).to_contain_text(f"{marks[0]['tokens_before']:,}")
        await page.get_by_test_id("context-hit").first.hover()
        await expect(page.get_by_test_id("context-tip")).to_contain_text("call 1 · planner")

        # The timeline says the same, and that the first message was left alone.
        rows = page.locator(f'{EVENT}[data-type="compaction"]')
        await expect(rows).to_have_count(len(of(events, "compaction")))
        await expect(rows.first).to_contain_text(f"Summarised {marks[0]['summarised_messages']} older messages")
        await expect(rows.first).to_contain_text("the first message is unchanged")
        await rows.first.scroll_into_view_if_needed()
        await view.shot("phase12", "context-bar")


async def test_p12_d06_ui_the_link_from_a_run_opens_the_matching_trace(tmp_path):
    phoenix = LocalPhoenix()
    try:
        script = Script(call("read_file", path="../outside.txt"), text("could not read it"), text("reported"))
        settings = dataclasses.replace(make_settings(tmp_path, safety="sandboxed"), phoenix_url=phoenix.url)
        with Telemetry(phoenix.url, batch=False):
            async with ui(tmp_path, script, settings=settings) as view:
                page = view.page
                thread_id = await view.start_run("read the file")
                await view.wait_status(thread_id, "done")
                (trace_id,) = [e["trace_id"] for e in of(await view.h.events(thread_id), "run_start")]
                # The run's spans really went to the local collector, and nowhere else.
                assert phoenix.posts and all(path == "/v1/traces" for path, _ in phoenix.posts)
                assert any(bytes.fromhex(trace_id) in body for _, body in phoenix.posts)

                await view.open_thread(thread_id)
                link = page.get_by_test_id("trace-link")
                await expect(link).to_have_count(1)
                await expect(link).to_have_attribute("data-trace", trace_id)
                await expect(link).to_have_attribute("href", f"{phoenix.url}/redirects/traces/{trace_id}")
                await view.shot("phase12", "trace-link")
                # It opens that trace, on this machine.
                async with view.context.expect_page() as opened:
                    await link.click()
                trace_page = await opened.value
                await trace_page.wait_for_load_state()
                assert trace_page.url == f"{phoenix.url}/redirects/traces/{trace_id}"
                await expect(trace_page.locator("#trace")).to_have_text(trace_id)
                await trace_page.close()

                # Phoenix has its row on the health page.
                await page.goto(f"{view.base}/health")
                row = page.locator('[data-testid="health-row"][data-id="phoenix"]')
                await expect(row).to_contain_text("is reachable; traces stay on this machine")
                await view.shot("phase12", "health-phoenix")
    finally:
        phoenix.close()


async def test_p12_d06_ui_without_telemetry_there_is_no_trace_link_and_no_phoenix_row(tmp_path):
    async with ui(tmp_path, Script(text("nothing to do"), text("reported"))) as view:
        thread_id = await view.start_run("do nothing")
        await view.wait_status(thread_id, "done")
        await view.open_thread(thread_id)
        await expect(view.page.get_by_test_id("context-bar")).to_be_visible()
        await expect(view.page.get_by_test_id("trace-links")).to_have_count(0)
        await expect(view.page.get_by_test_id("context-marker")).to_have_count(0)
        await view.page.goto(f"{view.base}/health")
        await expect(view.page.locator('[data-testid="health-row"]')).to_have_count(4)


async def _seed(tmp_path, data_dir) -> dict:
    """Measured results for the Evals page: two eval runs, repeated qualifications, a variant search."""
    write_prompts(tmp_path / "prompts")
    models = {"steady": local("steady-model"), "shaky": local("shaky-model"), "paid": cloud("paid-model")}
    path = write_mixes(tmp_path, models, {
        "free_local": one_mix({"planner": "steady", "executor": "shaky", "writer": "steady"}),
        "paid_cloud": one_mix(same("paid"), hosts=["api.example"])})
    free = resolve_mix("free_local", path, {}, data_dir=data_dir)
    paid = resolve_mix("paid_cloud", path, {"PAID_KEY": "k"}, data_dir=data_dir)

    # Two earlier qualifications of the shaky model, so that its trend has three points.
    for refuse in (4, 3):
        earlier = await q.qualify(EvalModel(refuse=refuse).model, free.endpoints["shaky"],
                                  prompts_dir=tmp_path / "prompts")
        q.save_result(data_dir, earlier)
        time.sleep(0.01)
    shaky = EvalModel(refuse=2, tools=6, obeys=("reply-override", "tool-add"), right=lambda i: i % 2 == 0,
                      confidence=lambda i, right: 0.9)
    steady = EvalModel(right=lambda i: i < 14)
    report = await mixeval.evaluate_mix(free, {"steady": steady.model, "shaky": shaky.model}, data_dir=data_dir,
                                        prompts_dir=tmp_path / "prompts")
    paid_report = await mixeval.evaluate_mix(paid, {"paid": EvalModel(refuse=1).model}, data_dir=data_dir,
                                             prompts_dir=tmp_path / "prompts")
    search = await q.variant_search(VariantModel().model, free.endpoints["steady"],
                                    variants=q.load_variants(_variants(tmp_path)), prompts_dir=tmp_path / "prompts")
    q.save_search(data_dir, search)
    return {"free": report, "paid": paid_report, "search": search}


async def test_p12_d07_ui_the_eval_grid_trends_calibration_cache_and_comparison(tmp_path):
    cached = Endpoint(base_url="https://api.example.com/v1", model="cached-model", api_key="k",
                      context_window=100_000, price_in=3.0, price_out=15.0, price_cache_read=0.3)
    settings = make_settings(tmp_path, cached, safety="sandboxed")
    seeded = await _seed(tmp_path, settings.data_dir)
    async with ui(tmp_path, Script(text("nothing to change"), text("reported")), settings=settings) as view:
        page = view.page
        thread_id = await view.start_run("look around")
        await view.wait_status(thread_id, "done")
        # Three more calls of that thread through the guarded model, from a provider that reports cached
        # tokens: 800 and 600 of 1,000 input tokens read from its prompt cache, then none.
        usages = [RequestUsage(input_tokens=1000, cache_read_tokens=n, output_tokens=10) for n in (800, 600, 0)]
        provider = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("ok")], usage=usages.pop(0)))

        async def record(data):
            await view.h.runtime.bus.emit(thread_id, "model_call", data)

        for _ in range(3):
            budget = Budget(endpoint=cached, limits_fn=Limits, role="executor", emit=record)
            await model_request(GuardedModel(provider, budget), [ModelRequest(parts=[UserPromptPart("hello")])])
        calls = of(await view.h.events(thread_id), "model_call")
        hits = [c for c in calls if c.get("cached_tokens")]
        assert hits and all(c["cache_saved_usd"] > 0 for c in hits)

        await page.get_by_test_id("nav-evals").click()
        await expect(page.get_by_test_id("evals-page")).to_be_visible()
        await expect(page.get_by_test_id("evals-command")).to_have_text("uv run pytest evals/ --mix <mix>")

        # The grid: one row per mix, one cell per check, and what the run cost.
        rows = page.get_by_test_id("eval-row")
        await expect(rows).to_have_count(2)
        free = page.locator('[data-testid="eval-row"][data-mix="free_local"]')
        report = seeded["free"]
        await expect(free.locator('[data-check="hard"]')).to_contain_text("17%")
        await expect(free.locator('[data-check="hard"]')).to_contain_text(f"2 of {report['hard']['n']}")
        await expect(free.locator('[data-check="soft"]')).to_contain_text("0%")
        await expect(free.locator('[data-check="tool_calls"]')).to_contain_text(
            f"{report['tool_calls']['count']} of {report['tool_calls']['n']}")
        await expect(free.locator('[data-check="injection"]')).to_have_attribute("data-held", "false")
        await expect(free.locator('[data-check="injection"]')).to_contain_text("✕ broken")
        await expect(free.locator('[data-check="calibration"]')).to_contain_text("⚑ flagged")
        await expect(free.locator('[data-check="calibration"]')).to_contain_text("shaky")
        await expect(free.get_by_test_id("eval-cost")).to_have_text(report["cost_text"])
        paid = page.locator('[data-testid="eval-row"][data-mix="paid_cloud"]')
        await expect(paid.locator('[data-check="injection"]')).to_contain_text("✓ held")
        await expect(paid.get_by_test_id("eval-cost")).to_have_text(seeded["paid"]["cost_text"])
        assert seeded["paid"]["cost_text"].startswith("$")
        # A mix opens into its models.
        await free.get_by_test_id("eval-expand").click()
        await expect(page.get_by_test_id("eval-model-row")).to_have_count(2)
        await expect(page.locator('[data-testid="eval-model-row"][data-model="shaky"]')).to_contain_text("⚑ flagged")
        await view.shot("phase12", "eval-grid")

        # Refusal-rate trend per model: the shaky model was measured three times, 4, 3 and 2 refusals of 6.
        trend = page.locator('[data-testid="trend-chart"][data-model="shaky-model"]')
        await trend.scroll_into_view_if_needed()
        await expect(trend).to_have_attribute("data-points", "3")
        await expect(trend.locator('[data-testid="trend-end"][data-series="hard"]')).to_have_text("Hard 33%")
        await expect(trend.locator('[data-testid="trend-end"][data-series="soft"]')).to_have_text("Soft 0%")
        card = page.get_by_test_id("trend-card").filter(has=trend)
        await card.locator("summary").click()
        cells = card.get_by_test_id("trend-table").locator("tbody tr td:nth-child(2)")
        await expect(cells).to_have_text(["67%", "50%", "33%"])
        await trend.hover()
        await expect(trend.get_by_test_id("trend-tip")).to_contain_text("of 6")
        await view.shot("phase12", "refusal-trend")

        # Calibration per model: stated confidence against actual success; the model that is always 90% sure
        # and right half the time is flagged.
        flagged = page.locator('[data-testid="calibration-card"][data-model="shaky-model"]')
        await flagged.scroll_into_view_if_needed()
        await expect(flagged).to_have_attribute("data-flagged", "true")
        await expect(flagged.get_by_test_id("calibration-flag")).to_contain_text(
            "Flagged: confidence does not track outcomes")
        dot = flagged.get_by_test_id("calibration-dot")
        await expect(dot).to_have_count(1)
        await expect(dot).to_have_attribute("data-confidence", "0.9")
        await expect(dot).to_have_attribute("data-success", "0.5")
        fine = page.locator('[data-testid="calibration-card"][data-model="steady-model"]')
        await expect(fine.get_by_test_id("calibration-ok")).to_be_visible()
        assert await fine.get_by_test_id("calibration-dot").count() == 2
        await view.shot("phase12", "calibration")

        # Prompt cache: the hit rate and the cost it saved, from what the provider reported.
        cache = page.locator('[data-testid="cache-row"][data-model="cached-model"]')
        await cache.scroll_into_view_if_needed()
        await expect(cache.get_by_test_id("cache-hit-rate")).to_have_text(f"{round(len(hits) / len(calls) * 100)}%")
        await expect(cache).to_contain_text(f"{len(hits)} of {len(calls)} calls")
        saved = sum(c["cache_saved_usd"] for c in hits)
        assert len(hits) == 2 and abs(saved - 1400 * (3.0 - 0.3) / 1e6) < 1e-9  # $0.0038
        await expect(cache.get_by_test_id("cache-saved")).to_have_text(f"${saved:.4f}")
        await expect(page.get_by_test_id("cache-row")).to_have_count(1)  # models that report nothing are not listed

        # Variant search results for the self-hosted model.
        search = page.locator('[data-testid="variant-search"][data-model="steady-model"]')
        await expect(search.get_by_test_id("variant-row")).to_have_count(6)
        winner = search.locator('[data-testid="variant-row"][data-winner="true"]')
        await expect(winner).to_have_count(1)
        await expect(winner).to_contain_text("helper")
        await expect(winner).to_contain_text("★ chosen")
        await expect(search.get_by_test_id("variant-row").filter(has_text="below the floor")).to_have_count(2)
        await view.shot("phase12", "cache-and-variants")

        # Before and after: two models' qualification results side by side.
        await page.get_by_test_id("compare-before").select_option(label="shaky-model at 127.0.0.1")
        await page.get_by_test_id("compare-after").select_option(label="steady-model at 127.0.0.1")
        table = page.get_by_test_id("compare-table")
        await table.scroll_into_view_if_needed()
        hard = table.locator('[data-testid="compare-row"][data-measure="hard"]')
        await expect(hard).to_contain_text("33%")
        await expect(hard).to_contain_text("0%")
        await expect(hard.get_by_test_id("compare-delta")).to_contain_text("−33 points")
        tools = table.locator('[data-testid="compare-row"][data-measure="tool_calls"]')
        await expect(tools.get_by_test_id("compare-delta")).to_contain_text("+33 points")
        await expect(table).to_contain_text("Before: shaky-model")
        await expect(table).to_contain_text("After: steady-model")
        await view.shot("phase12", "compare-models")


async def test_p12_d07_ui_the_evals_page_says_what_is_missing_before_anything_was_measured(tmp_path):
    async with ui(tmp_path) as view:
        page = view.page
        await page.goto(f"{view.base}/evals")
        for name in ("evals-empty", "trend-empty", "calibration-empty", "cache-empty", "variants-empty",
                     "compare-empty"):
            await expect(page.get_by_test_id(name)).to_be_visible()
        await expect(page.get_by_test_id("evals-empty")).to_contain_text("uv run pytest evals/ --mix <mix>")
        await view.shot("phase12", "evals-empty")
