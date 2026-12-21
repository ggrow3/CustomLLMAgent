"""Model construction and the per-call guard.

Phase 1 (minimal): one OpenAI-compatible endpoint from `.env` serves every
role. Two things sit between the agents and that endpoint:

- `GuardTransport`: the single HTTP transport for model traffic. It raises
  before any network call to a host that is not on the allowlist
  (`architecture.md` A10).
- `GuardedModel`: wraps whatever model is in use and, before every request,
  enforces the step limit, the context guard (A11) and the cost cap (A5);
  after it, records tokens and cost and emits the `model_call` event.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable

import httpx2 as httpx
from pydantic_ai import PartDeltaEvent, PartStartEvent, TextPart, TextPartDelta
from pydantic_ai.direct import model_request
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.settings import ModelSettings

from app.config import ConfigError, Endpoint, Limits, Settings
from app.costs import check_cap_before_call, cost_of_call
from app.redact import scrub, scrub_text
from app.safety import StepLimitExceeded
from app.state import empty_cost, sum_cost


class HostNotAllowed(Exception):
    """A model request was aimed at a host outside the allowlist."""

    def __init__(self, host: str, allowed: frozenset[str]) -> None:
        super().__init__(
            f"request to host {host!r} blocked: not in the allowlist {sorted(allowed)}"
        )
        self.host = host


class ContextFull(Exception):
    """The next request would not fit in the model's context window."""

    def __init__(self, estimated: int, limit: int) -> None:
        super().__init__(
            f"request of about {estimated} tokens would exceed the context limit of {limit}"
        )
        self.estimated, self.limit = estimated, limit


class GuardTransport(httpx.AsyncBaseTransport):
    """Rejects requests to hosts outside the allowlist before they are sent."""

    def __init__(self, allowed_hosts: set[str] | frozenset[str], inner: httpx.AsyncBaseTransport | None = None) -> None:
        self.allowed = frozenset(h.lower() for h in allowed_hosts)
        self._inner = inner or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = (request.url.host or "").lower()
        if host not in self.allowed:
            raise HostNotAllowed(host, self.allowed)
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def guarded_http_client(
    allowed_hosts: set[str], inner: httpx.AsyncBaseTransport | None = None
) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=GuardTransport(allowed_hosts, inner), timeout=httpx.Timeout(600.0, connect=10.0)
    )


def allowed_hosts(settings: Settings) -> set[str]:
    """The host allowlist: the configured endpoint and the ladder hosts (A10)."""
    return {settings.endpoint.host, *(endpoint.host for endpoint in settings.ladder)}


def build_endpoint_model(
    endpoint: Endpoint, http_client: httpx.AsyncClient | None = None, allowed: set[str] | None = None
) -> Model:
    """The OpenAI-compatible model for an endpoint.

    Its HTTP client talks only to hosts on the allowlist: by default the
    endpoint's own host.
    """
    client = http_client or guarded_http_client(allowed or {endpoint.host})
    provider = OpenAICompatibleProvider(
        "endpoint",
        base_url=endpoint.base_url,
        # Local servers usually need no key, but the client requires a value.
        api_key=endpoint.api_key or "not-needed",
        http_client=client,
    )
    return OpenAIChatModel(endpoint.model, provider=provider)


def build_judge_model(endpoint: Endpoint) -> Model:
    """The judge model. It is local, and its client can reach nothing else."""
    if not endpoint.is_local:
        raise ConfigError(f"the judge model must be local, got host {endpoint.host!r}")
    return build_endpoint_model(endpoint, allowed={endpoint.host})


def model_judge(model: Model, record: Callable[[int, int, float, str], Awaitable[None]] | None = None):
    """A judge for `app.refusal.Detector`: asks the model, returns its raw reply."""
    from app.refusal import JUDGE_INSTRUCTIONS, judge_prompt

    async def judge(request: str, reply: str) -> str:
        started = time.monotonic()
        response = await model_request(
            model,
            [ModelRequest(parts=[SystemPromptPart(JUDGE_INSTRUCTIONS), UserPromptPart(judge_prompt(request, reply))])],
            model_settings={"max_tokens": 120},
        )
        text = response_text(response)
        if record is not None:
            await record(response.usage.input_tokens or 0, response.usage.output_tokens or 0,
                         round(time.monotonic() - started, 3), text)
        return text

    return judge


# --- token estimation ------------------------------------------------------

_CHARS_PER_TOKEN = 3  # deliberately conservative: over-estimates token counts


def _text_of(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def estimate_tokens(messages: list[ModelMessage], params: ModelRequestParameters | None = None) -> int:
    """A conservative, tokenizer-free estimate of a request's input tokens."""
    chars = 0
    for message in messages:
        for part in message.parts:
            chars += len(_text_of(getattr(part, "content", None)))
            chars += len(_text_of(getattr(part, "args", None)))
            chars += len(getattr(part, "tool_name", "") or "")
    if params is not None:
        for tool in [*params.function_tools, *params.output_tools]:
            chars += len(tool.name) + len(tool.description or "")
            chars += len(_text_of(tool.parameters_json_schema))
    return math.ceil(chars / _CHARS_PER_TOKEN)


def context_limit(endpoint: Endpoint, limits: Limits) -> int:
    """Input tokens allowed in a request, after reserving room for the reply."""
    reserved = min(limits.max_output_tokens, endpoint.context_window // 4)
    return endpoint.context_window - reserved


# --- the per-call guard ----------------------------------------------------

Emit = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass
class Budget:
    """What one node invocation may spend, and what it has spent so far.

    `steps_before` and `spent_before` come from the run; the deltas
    accumulate here and are returned to the graph by the node. Limits are
    read through `limits_fn` at every call, so a limit that is lowered while
    the run is going takes effect at the next model call.
    """

    endpoint: Endpoint
    limits_fn: Callable[[], Limits]
    role: str
    steps_before: int = 0
    spent_before: float = 0.0
    emit: Emit | None = None  # the persisted model_call event
    emit_error: Emit | None = None  # the persisted model_error event
    # Stores what the call sent and received: (call id, fields).
    store: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None
    request: dict[str, Any] | None = None
    started: float = 0.0
    emit_live: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None  # transient
    step_delta: int = 0
    cost_delta: dict[str, Any] = field(default_factory=empty_cost)
    current_call: str | None = None
    # Called with the messages before each request; may raise to end the step.
    before_request: Callable[[list[ModelMessage]], None] | None = None
    # Refusal detection (M4). `classify` gives each reply a verdict, which goes
    # in the model_call event; `on_verdict` then counts it, and may raise to
    # set the reply aside. Both see every call this budget covers.
    classify: Callable[[list[ModelMessage], ModelResponse], Awaitable[dict[str, Any]]] | None = None
    on_verdict: Callable[[dict[str, Any], ModelResponse, dict[str, Any]], Awaitable[None]] | None = None
    messages: list[ModelMessage] | None = None
    refusals: dict[str, dict[str, int]] = field(default_factory=dict)  # "role|model" -> counts
    # Budgets that run in parallel on the same thread (research branches),
    # this one included. They are counted against the same limits.
    peers: list["Budget"] | None = None
    # A request has passed the checks and has not been counted yet. Parallel
    # branches count each other's, so together they cannot pass the step limit.
    in_flight: bool = False

    @property
    def limits(self) -> Limits:
        return self.limits_fn()

    @property
    def steps(self) -> int:
        return self.steps_before + sum(b.step_delta for b in (self.peers or [self]))

    @property
    def spent(self) -> float:
        return self.spent_before + sum(b.cost_delta["usd"] for b in (self.peers or [self]))


def response_text(response: ModelResponse) -> str:
    return "".join(part.content for part in response.parts if part.part_kind == "text")


class GuardedModel(WrapperModel):
    """Enforces the limits around every model request, streamed or not."""

    def __init__(self, wrapped: Model, budget: Budget) -> None:
        super().__init__(wrapped)
        self.budget = budget

    async def _before(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelSettings:
        b = self.budget
        limits = b.limits
        if b.before_request is not None:
            b.before_request(messages)
        under_way = sum(peer.in_flight for peer in (b.peers or []) if peer is not b)
        if b.steps + under_way >= limits.max_steps:
            raise StepLimitExceeded(limits.max_steps)

        estimated = estimate_tokens(messages, params)
        limit = context_limit(b.endpoint, limits)
        if estimated > limit:
            raise ContextFull(estimated, limit)

        check_cap_before_call(
            b.endpoint,
            spent_usd=b.spent,
            cap_usd=limits.max_cost_usd,
            estimated_tokens_in=estimated,
            max_tokens_out=limits.max_output_tokens,
        )
        b.in_flight = True  # no await since the checks: a peer cannot slip in between
        b.current_call = uuid.uuid4().hex[:12]
        b.messages = messages
        b.started = time.monotonic()
        sent = {**(model_settings or {}), "max_tokens": limits.max_output_tokens}
        b.request = scrub(
            {
                "model": b.endpoint.model,
                "host": b.endpoint.host,
                "role": b.role,
                # Exactly what was handed to the model: the conversation, the
                # tools it was offered and the settings.
                "messages": ModelMessagesTypeAdapter.dump_python(messages, mode="json"),
                "tools": [
                    {"name": tool.name, "description": tool.description, "parameters": tool.parameters_json_schema}
                    for tool in params.function_tools
                ],
                "settings": {k: v for k, v in sent.items() if isinstance(v, (str, int, float, bool, type(None)))},
            },
            [b.endpoint.api_key],
        )
        if b.emit_live is not None:
            await b.emit_live("model_start", {"call": b.current_call, "role": b.role})
        # The same bound the cap was checked against is sent to the model.
        return {**(model_settings or {}), "max_tokens": limits.max_output_tokens}

    async def _after(self, response: ModelResponse) -> None:
        b = self.budget
        usage = response.usage
        call = cost_of_call(b.endpoint, usage.input_tokens or 0, usage.output_tokens or 0)
        duration = round(time.monotonic() - b.started, 3)
        if b.store is not None and b.current_call and b.request is not None:
            raw = ModelMessagesTypeAdapter.dump_python([response], mode="json")[0]
            await b.store(b.current_call, {"request": b.request, "duration": duration,
                                           "response": scrub(raw, [b.endpoint.api_key])})
        b.step_delta += 1
        b.in_flight = False
        b.cost_delta = sum_cost(b.cost_delta, call.as_delta())
        # The reply is classified before anything acts on it. A refused call
        # has been paid for: its cost is counted above, whatever follows.
        found = await b.classify(b.messages or [], response) if b.classify is not None else None
        data = (
                {
                    "call": b.current_call,
                    "role": b.role,
                    "model": b.endpoint.model,
                    "host": b.endpoint.host,
                    "tokens_in": call.tokens_in,
                    "tokens_out": call.tokens_out,
                    "cost_state": call.state,
                    "cost_usd": call.usd,
                    "duration": duration,
                    # The final text. It equals the deltas, concatenated.
                    "text": response_text(response),
                }
        )
        if found is not None:
            data["refusal"] = found
        if b.emit is not None:
            await b.emit(data)
        if found is not None and b.on_verdict is not None:
            await b.on_verdict(found, response, data)

    async def _failed(self, exc: Exception) -> None:
        """Record a request that failed: what was sent, and the error, without secrets."""
        b = self.budget
        if not b.current_call or b.request is None:
            return
        error = scrub_text(f"{type(exc).__name__}: {exc}", [b.endpoint.api_key])
        duration = round(time.monotonic() - b.started, 3)
        if b.store is not None:
            await b.store(b.current_call, {"request": b.request, "duration": duration, "error": error})
        if b.emit_error is not None:
            await b.emit_error({"call": b.current_call, "role": b.role, "model": b.endpoint.model,
                                "host": b.endpoint.host, "error": error, "duration": duration})
        b.request = None

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        settings = await self._before(messages, model_settings, model_request_parameters)
        try:
            try:
                response = await super().request(messages, settings, model_request_parameters)
            except Exception as exc:
                await self._failed(exc)
                raise
            await self._after(response)
            return response
        finally:
            self.budget.in_flight = False

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: Any = None,
    ) -> AsyncIterator[StreamedResponse]:
        settings = await self._before(messages, model_settings, model_request_parameters)
        try:
            try:
                async with super().request_stream(messages, settings, model_request_parameters, run_context) as stream:
                    yield stream
            except Exception as exc:
                await self._failed(exc)
                raise
            # Reached only when the stream ran to its end. A call that is
            # cancelled part-way is not counted: its usage is not known.
            await self._after(stream.get())
        finally:
            self.budget.in_flight = False


def stream_handler(budget: Budget):
    """An agent event handler that publishes model text as it is generated."""

    async def handle(ctx: Any, events: Any) -> None:
        async for event in events:
            text: str | None = None
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                text = event.part.content
            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                text = event.delta.content_delta
            if text and budget.emit_live is not None:
                await budget.emit_live("model_delta", {"call": budget.current_call, "text": text})

    return handle
