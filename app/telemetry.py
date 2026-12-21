"""Traces, kept on this machine (`phase-12.md`).

OpenTelemetry spans from the graph (one per run, one per node), from
PydanticAI (agent runs, model requests, tools) and one per guarded model call
(tokens, cache hits, cost) go to a local Arize Phoenix container over
OTLP/HTTP. Nothing else receives them.

**Nothing leaves localhost.** Three independent checks hold that:

1. `PHOENIX_URL` is refused at startup unless its host is this machine.
2. The exporter checks its endpoint again before every export.
3. The HTTP session the exporter uses refuses any request, and any redirect,
   to a host that is not this machine.

The tracer provider is private to this module. It is never installed as the
process-wide provider, and no `OTEL_*` environment variable can add a second
destination: the one exporter is built here with an explicit endpoint.

Telemetry is off unless `PHOENIX_URL` is set. Every function here is then a
no-op, so the rest of the code calls them without asking.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import urlparse

import requests
from opentelemetry import trace as otel
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Span, Status, StatusCode

from app.config import ConfigError, is_local_host

PROJECT = "custom-llm-agent"
TRACES_PATH = "/v1/traces"  # Phoenix's OTLP/HTTP collector, on the same port as its UI
# Phoenix opens a trace from its OpenTelemetry trace id at this route.
TRACE_ROUTE = "/redirects/traces/{trace_id}"

# Attribute names Phoenix reads (the OpenInference conventions).
KIND = "openinference.span.kind"
SESSION = "session.id"
TOKENS_IN = "llm.token_count.prompt"
TOKENS_OUT = "llm.token_count.completion"
TOKENS_CACHED = "llm.token_count.prompt_details.cache_read"
COST = "llm.cost.total"
MODEL_NAME = "llm.model_name"


class TelemetryNotLocal(ConfigError):
    """Telemetry was pointed at a host that is not this machine."""


def _host(url: str) -> str | None:
    text = (url or "").strip()
    host = urlparse(text if "://" in text else f"http://{text}").hostname
    # urlparse strips the brackets of an IPv6 literal, so "::1" compares as it is.
    return host


def require_local(url: str, what: str = "PHOENIX_URL") -> str:
    """The URL without a trailing slash. Raises unless it is http(s) on this machine."""
    text = (url or "").strip().rstrip("/")
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise TelemetryNotLocal(f"{what} must be an http URL on this machine, such as http://127.0.0.1:6006")
    if not is_local_host(parsed.hostname):
        raise TelemetryNotLocal(
            f"{what} points at {parsed.hostname}, which is not this machine. Traces hold prompts, replies and "
            "tool output, so they are only ever sent to localhost. Run Phoenix locally "
            "(docker compose up -d phoenix) and set PHOENIX_URL=http://127.0.0.1:6006")
    return text


class LocalSession(requests.Session):
    """An HTTP session that can only reach this machine. A redirect goes through `send` too."""

    def __init__(self) -> None:
        super().__init__()
        self.trust_env = False  # no proxy from the environment: a proxy is another host

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        if not is_local_host(_host(request.url or "")):
            raise TelemetryNotLocal(f"telemetry refused a request to {_host(request.url or '')}: not this machine")
        kwargs["proxies"] = {}
        return super().send(request, **kwargs)


class LocalOnlyExporter(SpanExporter):
    """Exports spans to one endpoint, and only while that endpoint is on this machine."""

    def __init__(self, endpoint: str, inner: SpanExporter | None = None) -> None:
        self.endpoint = endpoint
        require_local(endpoint, "the telemetry endpoint")
        self.refused = 0
        self._inner = inner if inner is not None else OTLPSpanExporter(
            endpoint=endpoint, session=LocalSession(), timeout=5)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if not is_local_host(_host(self.endpoint)):
            self.refused += len(spans)
            return SpanExportResult.FAILURE
        try:
            return self._inner.export(spans)
        except TelemetryNotLocal:
            self.refused += len(spans)
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


class Telemetry:
    """The tracing set-up of one process. `start()` turns it on, `stop()` flushes and turns it off."""

    def __init__(self, url: str, *, exporter: SpanExporter | None = None, batch: bool = True) -> None:
        self.url = require_local(url)
        self.endpoint = self.url + TRACES_PATH
        self.exporter = LocalOnlyExporter(self.endpoint, exporter)
        self.provider = TracerProvider(resource=Resource.create({
            "service.name": PROJECT, "openinference.project.name": PROJECT}))
        self.provider.add_span_processor(
            BatchSpanProcessor(self.exporter) if batch else SimpleSpanProcessor(self.exporter))
        self.tracer = self.provider.get_tracer("app.telemetry")

    def trace_url(self, trace_id: str) -> str:
        return self.url + TRACE_ROUTE.format(trace_id=trace_id)

    def start(self) -> "Telemetry":
        from pydantic_ai import Agent
        from pydantic_ai.models.instrumented import InstrumentationSettings

        global _ACTIVE
        _ACTIVE = self
        # PydanticAI's own spans (agent run, model request, tool) go to the same private provider.
        Agent.instrument_all(InstrumentationSettings(tracer_provider=self.provider))
        return self

    def flush(self) -> None:
        self.provider.force_flush(5000)

    def stop(self) -> None:
        from pydantic_ai import Agent

        global _ACTIVE
        if _ACTIVE is self:
            _ACTIVE = None
            Agent.instrument_all(False)
        self.provider.shutdown()

    def __enter__(self) -> "Telemetry":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


_ACTIVE: Telemetry | None = None


def active() -> Telemetry | None:
    return _ACTIVE


def from_settings(settings: Any) -> Telemetry | None:
    """The telemetry the settings ask for, not yet started. None when PHOENIX_URL is not set."""
    url = getattr(settings, "phoenix_url", None)
    return Telemetry(url) if url else None


def _hex(trace_id: int) -> str:
    return format(trace_id, "032x")


@contextmanager
def run_span(thread_id: str, **attributes: Any) -> Iterator[str | None]:
    """One trace per run of a thread. Yields the trace id (hex), or None when telemetry is off."""
    telemetry = _ACTIVE
    if telemetry is None:
        yield None
        return
    # A new root: a run never joins a trace that happens to be current.
    with telemetry.tracer.start_as_current_span(
            "run", context=otel.set_span_in_context(otel.INVALID_SPAN),
            attributes={KIND: "CHAIN", SESSION: thread_id, "agent.thread_id": thread_id,
                        **{f"agent.{k}": v for k, v in attributes.items() if v is not None}}) as span:
        yield _hex(span.get_span_context().trace_id)


def traced(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a graph node so that each execution is a span. Its duration is the node's latency."""

    @functools.wraps(fn)
    async def node(*args: Any, **kwargs: Any) -> Any:
        telemetry = _ACTIVE
        if telemetry is None:
            return await fn(*args, **kwargs)
        with telemetry.tracer.start_as_current_span(
                name, attributes={KIND: "CHAIN", "langgraph.node": name, "agent.tool_retries": 0},
                record_exception=False, set_status_on_exception=False) as span:
            try:
                update = await fn(*args, **kwargs)
            except BaseException as exc:
                # A pause for approval ends the node the same way; it is not a failure.
                if type(exc).__name__ not in ("GraphInterrupt", "ParentCommand", "CancelledError"):
                    span.record_exception(exc)
                    span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                else:
                    span.set_attribute("agent.interrupted", True)
                raise
            if isinstance(update, dict):
                if isinstance(update.get("tool_retries"), int):
                    span.set_attribute("agent.tool_retries", update["tool_retries"])
                cost = update.get("cost")
                if isinstance(cost, dict):
                    span.set_attribute("agent.cost_usd", float(cost.get("usd") or 0.0))
                    span.set_attribute("agent.tokens_in", int(cost.get("tokens_in") or 0))
                    span.set_attribute("agent.tokens_out", int(cost.get("tokens_out") or 0))
                if update.get("status"):
                    span.set_attribute("agent.status", str(update["status"]))
            return update

    return node


def _node_span() -> Span | None:
    span = otel.get_current_span()
    return span if span.is_recording() else None


def note_call(data: dict[str, Any]) -> None:
    """Record one guarded model call: its tokens, whether the prompt cache was hit, and its cost."""
    telemetry = _ACTIVE
    if telemetry is None:
        return
    cached = int(data.get("cached_tokens") or 0)
    attributes: dict[str, Any] = {
        KIND: "LLM", MODEL_NAME: str(data.get("backend_model") or data.get("model") or ""),
        TOKENS_IN: int(data.get("tokens_in") or 0), TOKENS_OUT: int(data.get("tokens_out") or 0),
        TOKENS_CACHED: cached, "agent.cache_hit": cached > 0,
        "agent.role": str(data.get("role") or ""), "agent.host": str(data.get("backend_host") or data.get("host") or ""),
        "agent.cost_state": str(data.get("cost_state") or ""), "agent.duration_s": float(data.get("duration") or 0.0),
    }
    if data.get("call"):
        attributes["agent.call"] = str(data["call"])
    if data.get("cost_usd") is not None:
        attributes[COST] = float(data["cost_usd"])
        attributes["agent.cost_usd"] = float(data["cost_usd"])
    if data.get("cache_saved_usd") is not None:
        attributes["agent.cache_saved_usd"] = float(data["cache_saved_usd"])
    if data.get("failover") is not None:
        attributes["agent.failover"] = bool(data["failover"])
    # The call has already happened: the span is a record of it, placed under the node that made it.
    telemetry.tracer.start_span("model_call", attributes=attributes).end()


def note_tool_retry(tool: str | None, reason: str = "") -> None:
    """Record that a tool call was sent back to the model to be tried again."""
    span = _node_span()
    if _ACTIVE is None or span is None:
        return
    span.add_event("tool_retry", {"tool.name": tool or "", "reason": reason[:500]})


def note_compaction(data: dict[str, Any]) -> None:
    span = _node_span()
    if _ACTIVE is None or span is None:
        return
    span.add_event("summarisation", {k: v for k, v in data.items() if isinstance(v, (bool, int, float, str))})
