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
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx2 as httpx
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.settings import ModelSettings

from app.config import Endpoint, Limits
from app.costs import check_cap_before_call, cost_of_call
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


def build_endpoint_model(endpoint: Endpoint, http_client: httpx.AsyncClient | None = None) -> Model:
    """The OpenAI-compatible model for the configured endpoint.

    The only host its HTTP client will talk to is the endpoint's own.
    """
    client = http_client or guarded_http_client({endpoint.host})
    provider = OpenAICompatibleProvider(
        "endpoint",
        base_url=endpoint.base_url,
        # Local servers usually need no key, but the client requires a value.
        api_key=endpoint.api_key or "not-needed",
        http_client=client,
    )
    return OpenAIChatModel(endpoint.model, provider=provider)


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

EmitModelCall = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass
class Budget:
    """What one node invocation may spend, and what it has spent so far.

    `steps_before` and `spent_before` come from graph state; the deltas
    accumulate here and are returned to the graph by the node.
    """

    endpoint: Endpoint
    limits: Limits
    role: str
    steps_before: int = 0
    spent_before: float = 0.0
    emit: EmitModelCall | None = None
    step_delta: int = 0
    cost_delta: dict[str, Any] = field(default_factory=empty_cost)

    @property
    def steps(self) -> int:
        return self.steps_before + self.step_delta

    @property
    def spent(self) -> float:
        return self.spent_before + self.cost_delta["usd"]


class GuardedModel(WrapperModel):
    """Enforces the limits around every model request."""

    def __init__(self, wrapped: Model, budget: Budget) -> None:
        super().__init__(wrapped)
        self.budget = budget

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        b = self.budget
        if b.steps >= b.limits.max_steps:
            raise StepLimitExceeded(b.limits.max_steps)

        estimated = estimate_tokens(messages, model_request_parameters)
        limit = context_limit(b.endpoint, b.limits)
        if estimated > limit:
            raise ContextFull(estimated, limit)

        check_cap_before_call(
            b.endpoint,
            spent_usd=b.spent,
            cap_usd=b.limits.max_cost_usd,
            estimated_tokens_in=estimated,
            max_tokens_out=b.limits.max_output_tokens,
        )

        # The same bound the cap was checked against is sent to the model.
        settings: ModelSettings = {**(model_settings or {}), "max_tokens": b.limits.max_output_tokens}
        response = await super().request(messages, settings, model_request_parameters)

        usage = response.usage
        call = cost_of_call(b.endpoint, usage.input_tokens or 0, usage.output_tokens or 0)
        b.step_delta += 1
        b.cost_delta = sum_cost(b.cost_delta, call.as_delta())
        if b.emit is not None:
            await b.emit(
                {
                    "role": b.role,
                    "model": b.endpoint.model,
                    "host": b.endpoint.host,
                    "tokens_in": call.tokens_in,
                    "tokens_out": call.tokens_out,
                    "cost_state": call.state,
                    "cost_usd": call.usd,
                }
            )
        return response
