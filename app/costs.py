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

    def __init__(self, host: str) -> None:
        super().__init__(
            f"MAX_COST_USD is set but {host} has no PRICE_IN / PRICE_OUT; "
            "a call with unknown cost is refused while a cap is set"
        )
        self.host = host


def cost_state(endpoint: Endpoint) -> CostState:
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


def cost_of_call(endpoint: Endpoint, tokens_in: int, tokens_out: int) -> CallCost:
    state = cost_state(endpoint)
    usd = price(endpoint, tokens_in, tokens_out) if state == "priced" else None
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
    state = cost_state(endpoint)
    if state == "local":
        return
    if state == "unknown":
        raise CostUnknown(endpoint.host)
    worst_case = price(endpoint, estimated_tokens_in, max_tokens_out)
    if spent_usd + worst_case > cap_usd:
        raise CostCapExceeded(spent_usd, worst_case, cap_usd)
