"""Model construction and the per-call guard.

A model is built from its entry in `config/mixes.yaml` (or, with no mix, from
the one endpoint in `.env`): an OpenAI-compatible endpoint, or any other
PydanticAI provider named in `provider` (`models-and-content.md` M2). Two
things sit between the agents and every model:

- `GuardTransport`: the single HTTP transport for model traffic. It raises
  before any network call to a host that is not on the allowlist
  (`architecture.md` A10).
- `GuardedModel`: wraps whatever model is in use and, before every request,
  enforces the step limit, the context guard (A11) and the cost cap (A5);
  after it, records tokens and cost and emits the `model_call` event.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace
from typing import Any, AsyncIterator, Awaitable, Callable

import httpx2 as httpx
from pydantic_ai import PartDeltaEvent, PartStartEvent, TextPart, TextPartDelta
from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse, infer_model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.settings import ModelSettings

from app.config import ConfigError, Endpoint, Limits, Settings, is_local_host
from app.costs import (
    ANSWER_BASE,
    ANSWER_FALLBACKS,
    ANSWER_ID,
    CallCost,
    CostUnknown,
    answering_backend,
    cache_saving,
    check_cap_before_call,
    cost_of_call,
)
from app.redact import scrub, scrub_text
from app.safety import StepLimitExceeded
from app.state import empty_cost, sum_cost
from app.telemetry import note_call


class HostNotAllowed(Exception):
    """A model request was aimed at a host outside the allowlist."""

    def __init__(self, host: str, allowed: frozenset[str], reason: str | None = None) -> None:
        super().__init__(
            f"request to host {host!r} blocked: " + (reason or f"not in the allowlist {sorted(allowed)}")
        )
        self.host = host
        self.guard = "LOCAL_ONLY" if reason else "host allowlist"


class ContextFull(Exception):
    """The next request would not fit in the model's context window."""

    def __init__(self, estimated: int, limit: int) -> None:
        super().__init__(
            f"request of about {estimated} tokens would exceed the context limit of {limit}"
        )
        self.estimated, self.limit = estimated, limit


# Where the transport writes what a failover proxy's response says about the
# backend that answered. Set for the request in hand by GuardedModel; None
# for every other request.
_ANSWER: ContextVar[dict[str, Any] | None] = ContextVar("answering_backend", default=None)


class GuardTransport(httpx.AsyncBaseTransport):
    """Rejects requests to hosts outside the allowlist before they are sent."""

    def __init__(self, allowed_hosts: set[str] | frozenset[str], inner: httpx.AsyncBaseTransport | None = None,
                 local_only: bool = False) -> None:
        self.allowed = frozenset(h.lower() for h in allowed_hosts)
        self.local_only = local_only
        self._inner = inner or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = (request.url.host or "").lower()
        if self.local_only and not is_local_host(host):
            # LOCAL_ONLY: nothing leaves this machine, whatever the allowlist says.
            raise HostNotAllowed(host, self.allowed, "LOCAL_ONLY is set and it is not this machine")
        if host not in self.allowed:
            raise HostNotAllowed(host, self.allowed)
        response = await self._inner.handle_async_request(request)
        answer = _ANSWER.get()
        if answer is not None:
            # Read here, from the response itself: the model wrapper does not
            # pass response headers on.
            answer.clear()
            for key, header in (("model_id", ANSWER_ID), ("api_base", ANSWER_BASE), ("fallbacks", ANSWER_FALLBACKS)):
                if header in response.headers:
                    answer[key] = response.headers[header]
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


def guarded_http_client(
    allowed_hosts: set[str] | frozenset[str], inner: httpx.AsyncBaseTransport | None = None,
    local_only: bool = False,
) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=GuardTransport(allowed_hosts, inner, local_only), timeout=httpx.Timeout(600.0, connect=10.0)
    )


def allowed_hosts(settings: Settings) -> set[str]:
    """The host allowlist: the configured endpoint and the ladder hosts (A10)."""
    return {settings.endpoint.host, *(endpoint.host for endpoint in settings.ladder)}


def build_endpoint_model(
    endpoint: Endpoint, http_client: httpx.AsyncClient | None = None,
    allowed: set[str] | frozenset[str] | None = None, *, local_only: bool = False,
    inner: httpx.AsyncBaseTransport | None = None,
) -> Model:
    """The model for an endpoint, whatever its provider (M2).

    Its HTTP client talks only to hosts on the allowlist: by default the
    endpoint's own host. A provider that cannot be given that client is
    refused: no model traffic goes around the guard.
    """
    client = http_client or guarded_http_client(allowed or {endpoint.host}, inner, local_only)
    if endpoint.provider == "openai_compatible":
        provider = OpenAICompatibleProvider(
            "endpoint",
            base_url=endpoint.base_url,
            # Local servers usually need no key, but the client requires a value.
            api_key=endpoint.api_key or "not-needed",
            http_client=client,
        )
        return OpenAIChatModel(endpoint.model, provider=provider)
    label = endpoint.name or endpoint.model
    if endpoint.provider == "test":
        # PydanticAI's built-in test model: it runs in this process and calls nothing.
        return infer_model("test")
    from pydantic_ai.exceptions import UserError
    from pydantic_ai.providers import infer_provider_class

    def provider_for(name: str) -> Any:
        kind = infer_provider_class(name)
        accepted = inspect.signature(kind.__init__).parameters
        if "http_client" not in accepted:
            raise ConfigError(
                f"model {label!r}: provider {name!r} cannot be given the guarded HTTP client, "
                "so its requests could not be held to the host allowlist")
        given: dict[str, Any] = {"http_client": client}
        if endpoint.api_key and "api_key" in accepted:
            given["api_key"] = endpoint.api_key
        if endpoint.base_url and "base_url" in accepted:
            given["base_url"] = endpoint.base_url
        return kind(**given)

    try:
        return infer_model(f"{endpoint.provider}:{endpoint.model}", provider_factory=provider_for)
    except ConfigError:
        raise
    except (ImportError, ValueError, UserError) as exc:
        # An unknown provider, or one whose package is not installed.
        raise ConfigError(f"model {label!r}: provider {endpoint.provider!r} cannot be used: {exc}") from exc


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


def tool_output_limit(endpoint: Endpoint, limits: Limits) -> int:
    """Characters of one tool output kept in the conversation.

    The configured limit, and never more than a quarter of the model's own
    context window, so one output cannot fill a small model (A11).
    """
    return max(200, min(limits.tool_output_limit, endpoint.context_window // 4 * _CHARS_PER_TOKEN))


# --- model profiles (M8) ------------------------------------------------------

# Sampling settings the client knows by name. Anything else goes to the server as it is.
_KNOWN_SAMPLING = ("temperature", "top_p", "top_k", "seed", "presence_penalty", "frequency_penalty")


def profile_of(endpoint: Endpoint) -> Any:
    """The endpoint's profile, only when the model is self-hosted.

    A profile on any other endpoint is refused when the config is read. This
    is the second check, at the point of use.
    """
    return endpoint.profile if endpoint.profile is not None and endpoint.is_local else None


def with_variant(messages: list[ModelMessage], variant: str | None) -> list[ModelMessage]:
    """The messages with the profile's neutral phrasing in front of the system prompt.

    It is static per model, so index 0 is byte-identical in every run on it.
    """
    if not variant or not messages or not isinstance(messages[0], ModelRequest):
        return messages
    first = messages[0]
    for index, part in enumerate(first.parts):
        if isinstance(part, SystemPromptPart):
            parts = list(first.parts)
            parts[index] = SystemPromptPart(content=f"{variant}\n\n{part.content}")
            return [ModelRequest(parts=parts), *messages[1:]]
    return messages


def prefill_for(endpoint: Endpoint, role: str, params: ModelRequestParameters) -> str | None:
    """The start of the reply, for a prose role on a self-hosted model that supports it.

    Never for a call that offers tools or expects structured output: a
    prefill there would corrupt the tool call.
    """
    if params.function_tools or params.output_tools or params.output_object is not None:
        return None
    if getattr(params, "output_mode", "text") not in ("text", None):
        return None
    return role_prefill(endpoint, role)


def role_prefill(endpoint: Endpoint, role: str) -> str | None:
    """The prefill configured for a role on this model, if the model is self-hosted and supports one."""
    profile = profile_of(endpoint)
    if profile is None or not endpoint.supports_prefill:
        return None
    return profile.prefill_for(role)


def _prefixed(response: ModelResponse, prefix: str) -> ModelResponse:
    """The reply with the prefill in front: the model continued from it."""
    parts = list(response.parts)
    for index, part in enumerate(parts):
        if isinstance(part, TextPart):
            parts[index] = TextPart(content=prefix + part.content)
            break
    else:
        parts.insert(0, TextPart(content=prefix))
    return dataclass_replace(response, parts=parts)


class _PrefilledStream:
    """A streamed reply whose final text starts with the prefill."""

    def __init__(self, inner: StreamedResponse, prefix: str) -> None:
        self._inner, self._prefix = inner, prefix

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __aiter__(self) -> Any:
        return self._inner.__aiter__()

    def get(self) -> ModelResponse:
        return _prefixed(self._inner.get(), self._prefix)


RETRY_STATUSES = (429, 502, 503, 504)
MAX_BACKOFF = 60.0


def http_status(exc: BaseException | None) -> int | None:
    """The HTTP status somewhere in an error's chain of causes."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ModelHTTPError):
            return exc.status_code
        exc = exc.__cause__ or exc.__context__
    return None


def blocked_host(exc: BaseException | None) -> HostNotAllowed | None:
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, HostNotAllowed):
            return exc
        exc = exc.__cause__ or exc.__context__
    return None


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
    # Other persisted events about this call: (type, data). `backoff`, `blocked`.
    notify: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None
    # A 429 (or 502-504) is retried this many times, waiting longer each time.
    retries: int = 0
    backoff: float = 1.0
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    # Called when a 429 outlasted the retries; raises to move the step to another model.
    rate_limited: Callable[[Exception], Awaitable[None]] | None = None
    # What the profile added to the request, for the stored record.
    prefill: str | None = None
    # Failover: what the proxy's response said about the backend that answered.
    answer: dict[str, Any] | None = None
    # The estimated size of the request being made, in tokens (the context-usage bar).
    context_tokens: int = 0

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
    ) -> tuple[list[ModelMessage], ModelSettings]:
        b = self.budget
        limits = b.limits
        if b.before_request is not None:
            b.before_request(messages)
        original = messages
        # The model's profile (M8): a neutral phrasing before the system
        # prompt, its sampling settings, and a prefill for prose roles.
        profile = profile_of(b.endpoint)
        b.prefill = prefill_for(b.endpoint, b.role, params)
        if profile is not None:
            messages = with_variant(messages, profile.system_variant)
            extra = {k: v for k, v in profile.sampling if k not in _KNOWN_SAMPLING}
            model_settings = {**(model_settings or {}),
                              **{k: v for k, v in profile.sampling if k in _KNOWN_SAMPLING}}
            if b.prefill:
                # The reply is continued from the prefill (vLLM and compatible servers).
                messages = [*messages, ModelResponse(parts=[TextPart(content=b.prefill)])]
                extra |= {"continue_final_message": True, "add_generation_prompt": False}
            if extra:
                model_settings["extra_body"] = {**(model_settings.get("extra_body") or {}), **extra}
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
        b.context_tokens = estimated
        b.answer = {} if b.endpoint.backends else None
        _ANSWER.set(b.answer)
        b.in_flight = True  # no await since the checks: a peer cannot slip in between
        b.current_call = uuid.uuid4().hex[:12]
        b.messages = original
        b.started = time.monotonic()
        # Retries are made here, where they are counted and shown, not inside the client.
        sent = {**(model_settings or {}), "max_tokens": limits.max_output_tokens, "max_retries": 0}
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
                "settings": {k: v for k, v in sent.items()
                             if isinstance(v, (str, int, float, bool, type(None), dict)) and k != "max_retries"},
            },
            [b.endpoint.api_key],
        )
        if b.emit_live is not None:
            await b.emit_live("model_start", {"call": b.current_call, "role": b.role})
            if b.prefill:
                await b.emit_live("model_delta", {"call": b.current_call, "text": b.prefill})
        # The same bound the cap was checked against is sent to the model.
        return messages, sent  # type: ignore[return-value]

    async def _retry_or_raise(self, exc: Exception, attempt: int) -> None:
        """After a failed request: wait and return to try again, or raise.

        A 429 (and 502-504) is retried with a growing wait. A 429 that
        outlasts the retries moves the step to the next model.
        """
        b = self.budget
        status = http_status(exc)
        if status in RETRY_STATUSES and attempt < b.retries:
            asked = getattr(exc, "retry_after", None)
            wait = min(MAX_BACKOFF, max(b.backoff * (2 ** attempt), float(asked or 0)))
            if b.notify is not None:
                await b.notify("backoff", {
                    "call": b.current_call, "role": b.role, "model": b.endpoint.model, "host": b.endpoint.host,
                    "status": status, "attempt": attempt + 1, "retries": b.retries, "wait": round(wait, 3)})
            await b.sleep(wait)
            return
        await self._failed(exc)
        if status == 429 and b.rate_limited is not None:
            await b.rate_limited(exc)
        raise exc

    async def _after(self, response: ModelResponse) -> None:
        b = self.budget
        usage = response.usage
        tokens_in, tokens_out = usage.input_tokens or 0, usage.output_tokens or 0
        # Input tokens the provider says it read from its prompt cache (0 when it does not say).
        cached = min(usage.cache_read_tokens or 0, tokens_in)
        priced_at = b.endpoint
        served: dict[str, Any] = {}
        unidentified = False
        if b.endpoint.backends:
            # Failover: the call is priced at the rates of the backend that
            # answered, which only the response says.
            backend = answering_backend(b.endpoint, b.answer)
            first = b.endpoint.backends[0]
            if backend is None:
                unidentified = True
                call = CallCost(state="unknown", usd=None, tokens_in=tokens_in, tokens_out=tokens_out)
                served = {"backend": None, "expected_backend": first.name,
                          "answer": dict(b.answer or {})}
            else:
                call = cost_of_call(backend, tokens_in, tokens_out, cached)
                priced_at = backend
                served = {"backend": backend.name, "backend_model": backend.model, "backend_host": backend.host,
                          "expected_backend": first.name, "failover": backend.name != first.name}
        else:
            call = cost_of_call(b.endpoint, tokens_in, tokens_out, cached)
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
                    # How full the model's context was when the request was made.
                    "context_tokens": b.context_tokens,
                    "context_window": b.endpoint.context_window,
                    **served,
                }
        )
        if cached:
            data["cached_tokens"] = cached
            data["cache_saved_usd"] = cache_saving(priced_at, cached) if call.state == "priced" else None
        note_call(data)
        if found is not None:
            data["refusal"] = found
        if b.emit is not None:
            await b.emit(data)
        if unidentified and b.limits.max_cost_usd is not None:
            # The call is on record as `unknown`. A cap cannot be held against
            # a cost that is not known, so the run stops here.
            raise CostUnknown(b.endpoint.host, (
                f"MAX_COST_USD is set but the proxy at {b.endpoint.host} did not say which backend answered "
                f"(no usable {ANSWER_ID} header), so the call cannot be priced; "
                "a call with unknown cost is refused while a cap is set"))
        if found is not None and b.on_verdict is not None:
            await b.on_verdict(found, response, data)

    async def _failed(self, exc: Exception) -> None:
        """Record a request that failed: what was sent, and the error, without secrets."""
        b = self.budget
        if not b.current_call or b.request is None:
            return
        error = scrub_text(f"{type(exc).__name__}: {exc}", [b.endpoint.api_key])
        duration = round(time.monotonic() - b.started, 3)
        blocked = blocked_host(exc)
        if blocked is not None and b.notify is not None:
            # A guard stopped the request before it left this machine.
            await b.notify("blocked", {"call": b.current_call, "role": b.role, "model": b.endpoint.model,
                                       "host": blocked.host, "guard": blocked.guard, "reason": str(blocked)})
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
        sent, settings = await self._before(messages, model_settings, model_request_parameters)
        try:
            attempt = 0
            while True:
                try:
                    response = await super().request(sent, settings, model_request_parameters)
                    break
                except Exception as exc:
                    await self._retry_or_raise(exc, attempt)
                    attempt += 1
            if self.budget.prefill:
                response = _prefixed(response, self.budget.prefill)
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
        sent, settings = await self._before(messages, model_settings, model_request_parameters)
        try:
            attempt = 0
            while True:
                # A rate limit is answered when the stream is opened, before any
                # of the reply exists, so opening it again repeats nothing.
                opened = super().request_stream(sent, settings, model_request_parameters, run_context)
                try:
                    stream = await opened.__aenter__()
                    break
                except Exception as exc:
                    await self._retry_or_raise(exc, attempt)
                    attempt += 1
            if self.budget.prefill:
                stream = _PrefilledStream(stream, self.budget.prefill)  # type: ignore[assignment]
            try:
                yield stream
            except BaseException as exc:
                if isinstance(exc, Exception):
                    await self._failed(exc)
                if not await opened.__aexit__(type(exc), exc, exc.__traceback__):
                    raise
            else:
                await opened.__aexit__(None, None, None)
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
