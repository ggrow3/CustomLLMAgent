"""The PydanticAI agents used by the Coding graph."""

from __future__ import annotations

import re
from typing import Sequence

from pydantic import BaseModel, Field
from pydantic_ai import Agent, DeferredToolRequests, ModelRetry, TextOutput, Tool
from pydantic_ai.models import Model

from app.policy import system_prompt
from app.tools.files import ToolDeps, file_tools


class Plan(BaseModel):
    """The planner's output."""

    steps: list[str] = Field(description="Ordered, concrete steps that carry out the task.")


_LIST_MARK = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022])\s+")


def parse_plan(text: str) -> Plan:
    """Read a plan from plain text: one step per line.

    The planner answers in text rather than through a structured-output tool
    because small local models often get the nested arguments of such a tool
    wrong. Lines that carry a list marker are the steps; if no line has one,
    every non-empty line is a step.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    marked = [_LIST_MARK.sub("", line).strip() for line in lines if _LIST_MARK.match(line)]
    steps = [step for step in (marked or lines) if step]
    if not steps:
        raise ModelRetry("Reply with the steps as a numbered list, one step per line.")
    return Plan(steps=steps)


def build_planner(model: Model, policy: str, retries: int) -> Agent[None, Plan]:
    return Agent(
        model,
        output_type=TextOutput(parse_plan),
        system_prompt=system_prompt("planner", policy),
        retries=retries,
    )


def build_executor(
    model: Model,
    policy: str,
    retries: int,
    extra_tools: Sequence[Tool[ToolDeps]] = (),
) -> Agent[ToolDeps, str | DeferredToolRequests]:
    tools = [*file_tools(), *extra_tools]
    agent: Agent[ToolDeps, str | DeferredToolRequests] = Agent(
        model,
        deps_type=ToolDeps,
        output_type=[str, DeferredToolRequests],
        system_prompt=system_prompt("executor", policy),
        tools=tools,
        retries=retries,
    )
    names = "|".join(re.escape(tool.name) for tool in tools)
    written_call = re.compile(rf'"name"\s*:\s*"(?:{names})"')

    @agent.output_validator
    def calls_must_be_made_not_written(output: str | DeferredToolRequests) -> str | DeferredToolRequests:
        # Small models sometimes type a tool call out as JSON text instead of
        # making it. Nothing ran, so that reply is not a result.
        if isinstance(output, str) and written_call.search(output):
            raise ModelRetry(
                "You wrote tool calls as text, so nothing was run. Make the tool calls "
                "themselves, one at a time, instead of describing them."
            )
        return output

    return agent


def executor_prompt(task: str, plan: list[str]) -> str:
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(plan, start=1))
    return f"Task:\n{task}\n\nPlan:\n{steps}"
