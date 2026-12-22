"""The reflection agent (`metacognition.md` G4). It has no tools."""

from __future__ import annotations

from pydantic_ai import Agent
from pydantic_ai.models import Model

from app.policy import system_prompt


def build_risk_critic(model: Model, policy: str, retries: int) -> Agent[None, str]:
    """The critic of `--metacognition full`: no tools, one reply."""
    return Agent(model, output_type=str, system_prompt=system_prompt("risk_critic", policy), retries=retries)


def build_retrospector(model: Model, policy: str, retries: int) -> Agent[None, str]:
    """The end-of-run review (`metacognition.md` G7): no tools, one reply."""
    return Agent(model, output_type=str, system_prompt=system_prompt("retrospector", policy), retries=retries)


def build_reflector(model: Model, policy: str, retries: int) -> Agent[None, str]:
    return Agent(model, output_type=str, system_prompt=system_prompt("reflector", policy), retries=retries)
