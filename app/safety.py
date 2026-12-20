"""Safety tiers, the approval decision, and the step and retry limits.

Whether a tool call needs human approval is decided here, in code, from the
safety tier, the kind of tool and the taint flag (`architecture.md` A3, A8,
A9). The model has no say.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Tier = Literal["safe", "sandboxed", "autonomous"]
ToolKind = Literal["read", "write", "shell", "memory_write"]
Reason = Literal["tier", "taint", "network", "memory"]

TIERS: tuple[str, ...] = ("safe", "sandboxed", "autonomous")


class StepLimitExceeded(Exception):
    def __init__(self, limit: int) -> None:
        super().__init__(f"MAX_STEPS reached ({limit} model calls)")
        self.limit = limit


class ToolRetryLimitExceeded(Exception):
    def __init__(self, limit: int, detail: str = "") -> None:
        super().__init__(f"MAX_TOOL_RETRIES reached ({limit}){': ' + detail if detail else ''}")
        self.limit = limit


@dataclass(frozen=True)
class Decision:
    needs_approval: bool
    reasons: tuple[Reason, ...] = ()

    @property
    def reason(self) -> Reason | None:
        """The primary reason, shown to the user."""
        return self.reasons[0] if self.reasons else None


def decide(tier: str, kind: ToolKind, *, tainted: bool, network: bool = False) -> Decision:
    """Does this tool call need human approval, and why?

    - Read tools never need approval.
    - `autonomous` never asks.
    - `safe` asks for every write, shell and memory-write call.
    - `sandboxed` asks only when the thread is tainted, or for a
      network-enabled command.
    """
    if tier not in TIERS:
        raise ValueError(f"unknown safety tier: {tier!r}")
    if kind == "read" or tier == "autonomous":
        return Decision(False)

    reasons: list[Reason] = []
    if tier == "safe":
        reasons.append("tier")
    if network:
        reasons.append("network")
    if tainted:
        reasons.append("taint")
    if kind == "memory_write" and reasons:
        reasons.append("memory")
    return Decision(bool(reasons), tuple(reasons))
