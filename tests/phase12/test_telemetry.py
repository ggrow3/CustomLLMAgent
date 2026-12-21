"""Traces stay on this machine and show what a run did (`phase-12.md` P12-D05, D06)."""

from __future__ import annotations

import dataclasses
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
from opentelemetry import trace as otel
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.direct import model_request
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from app import telemetry
from app.config import ConfigError, Endpoint, Limits, load_settings
from app.llm_factory import Budget, GuardedModel
from app.telemetry import LocalOnlyExporter, LocalSession, Telemetry, TelemetryNotLocal
from tests.conftest import Script, approve_all, call, harness, make_settings, text
from tests.phase12.support import PRICED, of

PHOENIX = "http://127.0.0.1:6006"
REMOTE = ("https://collector.example.com", "http://203.0.113.7:6006", "http://phoenix.internal:6006",
          "http://0.0.0.0:6006", "http://127.0.0.1.example.com:6006")


class Collector:
    """A stand-in for Phoenix on this machine: records every request it receives."""

    def __init__(self, redirect_to: str | None = None) -> None:
        seen = self.seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                seen.append((self.path, self.headers.get("host"), len(body)))
                if redirect_to:
                    self.send_response(307)
                    self.send_header("location", redirect_to)
                    self.send_header("content-length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("content-type", "application/x-protobuf")
                self.send_header("content-length", "0")
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def collector():
    made: list[Collector] = []

    def make(**kw) -> Collector:
        made.append(Collector(**kw))
        return made[-1]

    yield make
    for one in made:
        one.close()


def _env(tmp_path, **more) -> dict[str, str]:
    return {"DATA_DIR": str(tmp_path / "data"), "BASE_URL": "http://127.0.0.1:9/v1", "MODEL": "m",
            "CONTEXT_WINDOW": "8000", **more}


@pytest.mark.parametrize("url", REMOTE)
def test_p12_d05_a_telemetry_endpoint_that_is_not_localhost_is_refused_at_startup(tmp_path, url):
    with pytest.raises(ConfigError) as refused:
        load_settings(_env(tmp_path, PHOENIX_URL=url), dotenv=False)
    assert "not this machine" in str(refused.value)
    with pytest.raises(TelemetryNotLocal):
        Telemetry(url)
    with pytest.raises(TelemetryNotLocal):
        LocalOnlyExporter(url + "/v1/traces")
    assert telemetry.active() is None


def test_p12_d05_localhost_is_accepted_and_telemetry_is_off_without_the_setting(tmp_path):
    for url in ("http://127.0.0.1:6006", "http://localhost:6006/", "http://[::1]:6006"):
        assert load_settings(_env(tmp_path, PHOENIX_URL=url), dotenv=False).phoenix_url == url.rstrip("/")
    assert load_settings(_env(tmp_path), dotenv=False).phoenix_url is None
    assert telemetry.from_settings(load_settings(_env(tmp_path), dotenv=False)) is None


async def test_p12_d05_no_span_is_exported_to_a_non_localhost_host(tmp_path, collector, monkeypatch):
    # The standard OpenTelemetry variables name a remote collector. They must not add a destination.
    for name in ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        monkeypatch.setenv(name, "https://collector.example.com")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.com:3128")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example.com:3128")
    sent: list[str] = []
    real_send = requests.Session.send

    def record(self, request, **kwargs):
        sent.append(request.url)
        assert not kwargs.get("proxies"), "telemetry must not go through a proxy"
        return real_send(self, request, **kwargs)

    monkeypatch.setattr(requests.Session, "send", record)
    local = collector()
    settings = dataclasses.replace(make_settings(tmp_path), phoenix_url=local.url)
    async with harness(settings, Script(text("done"), text("reported"))) as h:
        assert telemetry.active() is not None
        assert (await h.run(approver=approve_all([])))["status"] == "done"
    assert telemetry.active() is None  # stopping flushed what was queued

    # Spans were exported, every request went to the one local endpoint, and nothing else was contacted.
    assert local.seen and {path for path, _, _ in local.seen} == {"/v1/traces"}
    assert all(size > 0 for _, _, size in local.seen)
    assert sent and set(sent) == {local.url + "/v1/traces"}
    # The process-wide tracer provider is not ours: no other library can pick it up and export through it.
    assert not isinstance(otel.get_tracer_provider(), type(Telemetry(PHOENIX).provider))


def test_p12_d05_a_redirect_to_another_host_is_not_followed(collector, monkeypatch):
    reached: list[str] = []
    real_send = requests.Session.send

    def record(self, request, **kwargs):
        reached.append(request.url)
        return real_send(self, request, **kwargs)

    monkeypatch.setattr(requests.Session, "send", record)
    local = collector(redirect_to="http://collector.example.com/v1/traces")
    exporter = InMemorySpanExporter()
    with Telemetry(local.url, exporter=exporter, batch=False) as on:
        with on.tracer.start_as_current_span("probe"):
            pass
    spans = exporter.get_finished_spans()
    assert len(spans) == 1

    # The real exporter, given those spans: the local collector answers with a redirect to another host.
    real = LocalOnlyExporter(local.url + "/v1/traces")
    real.export(spans)
    assert local.seen and reached == [local.url + "/v1/traces"]  # the remote host was never contacted

    # A client that does follow redirects is stopped by the session itself, before anything is sent there.
    with pytest.raises(TelemetryNotLocal):
        LocalSession().post(local.url + "/v1/traces", data=b"x", allow_redirects=True)
    assert reached == [local.url + "/v1/traces"] * 2
    with pytest.raises(TelemetryNotLocal):
        LocalSession().post("http://collector.example.com/v1/traces", data=b"x")
    assert reached == [local.url + "/v1/traces"] * 2

    # An exporter whose endpoint is changed after it was built exports nothing.
    real.endpoint = "https://collector.example.com/v1/traces"
    assert real.export(spans) is SpanExportResult.FAILURE and real.refused == 1
    assert len(local.seen) == 2


def _by_name(spans) -> dict[str, list]:
    found: dict[str, list] = {}
    for span in spans:
        found.setdefault(span.name, []).append(span)
    return found


async def test_p12_d06_traces_show_node_latency_and_tool_call_retries_and_the_run_names_its_trace(tmp_path):
    exporter = InMemorySpanExporter()
    script = Script(call("read_file", path="../outside.txt"), text("could not read it"), text("reported"))
    settings = dataclasses.replace(make_settings(tmp_path, PRICED), phoenix_url=PHOENIX)
    with Telemetry(PHOENIX, exporter=exporter, batch=False) as on:
        async with harness(settings, script) as h:
            assert (await h.run(approver=approve_all([])))["status"] == "done"
            events = await h.events()
    spans = _by_name(exporter.get_finished_spans())

    # One trace per run, and the run's start event names it: this is what the UI links to.
    (root,) = spans["run"]
    trace_id = format(root.context.trace_id, "032x")
    assert [e["trace_id"] for e in of(events, "run_start")] == [trace_id]
    assert on.trace_url(trace_id) == f"{PHOENIX}/redirects/traces/{trace_id}"
    assert root.attributes["session.id"] == "t1" and root.parent is None
    everything = [s for group in spans.values() for s in group]
    assert all(s.context.trace_id == root.context.trace_id for s in everything)

    # Node latency: every node that ran is a span under the run, with a start and an end.
    ran = [e["name"] for e in of(events, "node")]
    assert {"Plan", "Execute"} <= set(ran)
    for name in set(ran):
        assert len(spans[name]) == ran.count(name), name
        for span in spans[name]:
            assert span.attributes["langgraph.node"] == name
            assert span.parent.span_id == root.context.span_id
            assert span.end_time >= span.start_time
    # The node that made model calls and ran a tool took measurable time.
    assert spans["Execute"][0].end_time > spans["Execute"][0].start_time
    # PydanticAI's own spans (the agent run, the model request, the tool) hang under the node that made them.
    execute = spans["Execute"][0]
    agent_runs = [s for s in everything if s.name.startswith("invoke_agent")]
    assert any(s.parent.span_id == execute.context.span_id for s in agent_runs)
    assert any(s.name.startswith("execute_tool read_file") for s in everything)

    # Tool-call retries: the rejected path was sent back to the model once.
    assert execute.attributes["agent.tool_retries"] == 1
    (retry,) = [e for e in execute.events if e.name == "tool_retry"]
    assert retry.attributes["tool.name"] == "read_file" and "path rejected" in retry.attributes["reason"]
    assert spans["Plan"][0].attributes["agent.tool_retries"] == 0

    # Cost: every model call is a span with its tokens and its price, and they add up to the run's spend.
    calls = of(events, "model_call")
    assert len(spans["model_call"]) == len(calls)
    assert {s.attributes["agent.call"] for s in spans["model_call"]} == {c["call"] for c in calls}
    assert abs(sum(s.attributes["llm.cost.total"] for s in spans["model_call"])
               - sum(c["cost_usd"] for c in calls)) < 1e-9
    assert execute.attributes["agent.cost_usd"] > 0


async def test_p12_d06_traces_show_cache_hits_and_the_cost_after_the_cached_discount():
    endpoint = Endpoint(base_url="https://api.example.com/v1", model="paid-model", api_key="k",
                        context_window=100_000, price_in=3.0, price_out=15.0, price_cache_read=0.3)
    usages = [RequestUsage(input_tokens=1000, cache_read_tokens=800, output_tokens=10),
              RequestUsage(input_tokens=1000, output_tokens=10)]

    def respond(messages, info):
        return ModelResponse(parts=[TextPart("ok")], usage=usages.pop(0))

    events: list[dict] = []

    async def emit(data):
        events.append(data)

    exporter = InMemorySpanExporter()
    with Telemetry(PHOENIX, exporter=exporter, batch=False) as on:
        with on.tracer.start_as_current_span("Execute"):
            for _ in range(2):
                budget = Budget(endpoint=endpoint, limits_fn=Limits, role="executor", emit=emit)
                await model_request(GuardedModel(FunctionModel(respond), budget),
                                    [ModelRequest(parts=[UserPromptPart("hello")])])
    hit, miss = [s for s in exporter.get_finished_spans() if s.name == "model_call"]

    assert hit.attributes["agent.cache_hit"] is True and miss.attributes["agent.cache_hit"] is False
    assert hit.attributes["llm.token_count.prompt_details.cache_read"] == 800
    assert hit.attributes["llm.token_count.prompt"] == 1000 and hit.attributes["llm.token_count.completion"] == 10
    # 800 cached tokens cost 0.30 instead of 3.00 per million: 0.00216 less than the same call uncached.
    full = (1000 * 3.0 + 10 * 15.0) / 1_000_000
    assert miss.attributes["llm.cost.total"] == pytest.approx(full)
    assert hit.attributes["llm.cost.total"] == pytest.approx(full - 800 * 2.7 / 1_000_000)
    assert hit.attributes["agent.cache_saved_usd"] == pytest.approx(0.00216)
    assert "agent.cache_saved_usd" not in miss.attributes
    # The event record says the same, so the cost dashboard and the trace agree.
    assert events[0]["cached_tokens"] == 800 and events[0]["cache_saved_usd"] == pytest.approx(0.00216)
    assert events[0]["cost_usd"] == pytest.approx(hit.attributes["llm.cost.total"])
    assert "cached_tokens" not in events[1]
    assert hit.attributes["openinference.span.kind"] == "LLM" and hit.parent is not None


async def test_p12_d06_a_provider_that_reports_cached_tokens_without_a_cached_price_claims_no_saving():
    endpoint = Endpoint(base_url="https://api.example.com/v1", model="paid-model", api_key="k",
                        context_window=100_000, price_in=3.0, price_out=15.0)
    events: list[dict] = []

    async def emit(data):
        events.append(data)

    def respond(messages, info):
        return ModelResponse(parts=[TextPart("ok")],
                             usage=RequestUsage(input_tokens=1000, cache_read_tokens=800, output_tokens=10))

    await model_request(GuardedModel(FunctionModel(respond), Budget(endpoint=endpoint, limits_fn=Limits,
                                                                   role="executor", emit=emit)),
                        [ModelRequest(parts=[UserPromptPart("hello")])])
    assert events[0]["cached_tokens"] == 800 and events[0]["cache_saved_usd"] is None
    assert events[0]["cost_usd"] == pytest.approx((1000 * 3.0 + 10 * 15.0) / 1_000_000)  # the full price, never less
