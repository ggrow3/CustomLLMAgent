"""The PydanticAI agents used by the Coding graph."""

from __future__ import annotations

from typing import Sequence

from pydantic import BaseModel, Field
from pydantic_ai import Agent, DeferredToolRequests, Tool
from pydantic_ai.models import Model

from app.policy import system_prompt
from app.tools.files import ToolDeps, file_tools


class Plan(BaseModel):
    """The planner's output."""

    steps: list[str] = Field(description="Ordered, concrete steps that carry out the task.")


def build_planner(model: Model, policy: str, retries: int) -> Agent[None, Plan]:
    return Agent(
        model,
        output_type=Plan,
        system_prompt=system_prompt("planner", policy),
        retries=retries,
    )


def build_executor(
    model: Model,
    policy: str,
    retries: int,
    extra_tools: Sequence[Tool[ToolDeps]] = (),
) -> Agent[ToolDeps, str | DeferredToolRequests]:
    return Agent(
        model,
        deps_type=ToolDeps,
        output_type=[str, DeferredToolRequests],
        system_prompt=system_prompt("executor", policy),
        tools=[*file_tools(), *extra_tools],
        retries=retries,
    )


def executor_prompt(task: str, plan: list[str]) -> str:
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(plan, start=1))
    return f"Task:\n{task}\n\nPlan:\n{steps}"
