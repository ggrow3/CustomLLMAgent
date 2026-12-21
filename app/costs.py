"""Cost accounting and the cost cap (`architecture.md` A5).

Cost has three states that are never conflated:

- `priced`:  a dollar amount, because the endpoint has prices configured;
- `local`:   a localhost endpoint, no charge;
- `unknown`: a remote endpoint with no prices configured. Never shown or
             summed as $0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from app.config import Endpoint
from app.state import empty_cost

CostState = Literal["priced", "local", "unknown"]


class CostCapExceeded(Exception):
    """The next model call could take the thread past MAX_COST_USD."""

    def __init__(self, spent: float, estimate: float, cap: float) -> None:
        super().__init__(
            f"cost cap reached: ${spent:.4f} spent, next call could cost up to "
            f"${estimate:.4f}, cap is ${cap:.4f}"
        )
        self.spent, self.estimate, self.cap = spent, estimate, cap


class CostUnknown(Exception):
    """A cap is set but the endpoint has no prices, so the cap cannot be enforced."""

    def __init__(self, host: str, message: str | None = None) -> None:
        super().__init__(message or (
            f"MAX_COST_USD is set but {host} has no PRICE_IN / PRICE_OUT; "
            "a call with unknown cost is refused while a cap is set"
        ))
        self.host = host


def cost_state(endpoint: Endpoint) -> CostState:
    if endpoint.backends:
        # Before a call through a failover proxy, any of its backends may
        # answer: the state is the least known of theirs.
        states = {cost_state(backend) for backend in endpoint.backends}
        return "unknown" if "unknown" in states else "priced" if "priced" in states else "local"
    if endpoint.is_local:
        return "local"
    if endpoint.priced:
        return "priced"
    return "unknown"


def price(endpoint: Endpoint, tokens_in: int, tokens_out: int) -> float:
    """Dollar cost of a call on a priced endpoint."""
    assert endpoint.price_in is not None and endpoint.price_out is not None
    return (tokens_in * endpoint.price_in + tokens_out * endpoint.price_out) / 1_000_000


@dataclass(frozen=True)
class CallCost:
    state: CostState
    usd: float | None  # None unless state == "priced"
    tokens_in: int
    tokens_out: int

    def as_delta(self) -> dict[str, Any]:
        delta = empty_cost()
        delta["tokens_in"] = self.tokens_in
        delta["tokens_out"] = self.tokens_out
        delta[f"{self.state}_calls"] = 1
        if self.state == "priced":
            delta["usd"] = self.usd or 0.0
        return delta


# What a LiteLLM proxy says about the deployment that answered (its response headers).
ANSWER_ID = "x-litellm-model-id"
ANSWER_BASE = "x-litellm-model-api-base"
ANSWER_FALLBACKS = "x-litellm-attempted-fallbacks"


def answering_backend(endpoint: Endpoint, answer: dict[str, Any] | None) -> Endpoint | None:
    """The backend that answered a call through a failover proxy, read from the response.

    The proxy names the deployment in `x-litellm-model-id` (the `model_info.id`
    of litellm_config.yaml, which is the backend's name in mixes.yaml). When
    that header is absent, `x-litellm-model-api-base` decides, if exactly one
    backend is at that host. None: the response does not say.
    """
    answer = answer or {}
    named = str(answer.get("model_id") or "").strip()
    for backend in endpoint.backends:
        if named and backend.name == named:
            return backend
    if named:
        return None  # it names a deployment this mix does not know: never guess
    base = str(answer.get("api_base") or "").strip()
    if base:
        from urllib.parse import urlparse

        host = (urlparse(base if "://" in base else f"http://{base}").hostname or "").lower()
        at_host = [b for b in endpoint.backends if b.host.lower() == host]
        if len(at_host) == 1:
            return at_host[0]
    return None


def worst_case(endpoint: Endpoint) -> Endpoint | None:
    """The dearest priced model a call to this endpoint could be answered by, or None."""
    priced = [e for e in (endpoint.backends or (endpoint,)) if cost_state(e) == "priced"]
    return max(priced, key=lambda e: (e.price_in or 0) + (e.price_out or 0)) if priced else None


def cache_saving(endpoint: Endpoint, cached: int) -> float | None:
    """What the prompt cache saved on a call, in USD. None: the cached rate is not known."""
    if not cached or endpoint.price_in is None or endpoint.price_cache_read is None:
        return None
    return max(0.0, cached * (endpoint.price_in - endpoint.price_cache_read) / 1_000_000)


def cost_of_call(endpoint: Endpoint, tokens_in: int, tokens_out: int, cached: int = 0) -> CallCost:
    """`cached` is the part of `tokens_in` the provider read from its prompt cache."""
    state = cost_state(endpoint)
    usd = price(endpoint, tokens_in, tokens_out) if state == "priced" else None
    if usd is not None:
        usd -= cache_saving(endpoint, min(cached, tokens_in)) or 0.0
    return CallCost(state=state, usd=usd, tokens_in=tokens_in, tokens_out=tokens_out)


def check_cap_before_call(
    endpoint: Endpoint,
    *,
    spent_usd: float,
    cap_usd: float | None,
    estimated_tokens_in: int,
    max_tokens_out: int,
) -> None:
    """Refuse a call that could exceed the cap, before it is sent.

    The worst case is estimated from the request size and the output-token
    bound that is also sent to the model, so the cap is enforced ahead of the
    spend rather than after it.
    """
    if cap_usd is None:
        return
    if endpoint.backends:
        # Which backend answers is known only from the response, so the call
        # must fit under the cap whichever one it is.
        for backend in endpoint.backends:
            check_cap_before_call(backend, spent_usd=spent_usd, cap_usd=cap_usd,
                                  estimated_tokens_in=estimated_tokens_in, max_tokens_out=max_tokens_out)
        return
    state = cost_state(endpoint)
    if state == "local":
        return
    if state == "unknown":
        raise CostUnknown(endpoint.host)
    worst_case = price(endpoint, estimated_tokens_in, max_tokens_out)
    if spent_usd + worst_case > cap_usd:
        raise CostCapExceeded(spent_usd, worst_case, cap_usd)
