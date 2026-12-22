"""The PydanticAI agents used by the Coding graph."""

from __future__ import annotations

import re
from typing import Any, Sequence

from pydantic import BaseModel, Field
from pydantic_ai import Agent, DeferredToolRequests, ModelRetry, TextOutput, Tool
from pydantic_ai.models import Model

from app.metacognition import split_assessment
from app.policy import system_prompt
from app.tools.files import ToolDeps, file_tools


class Plan(BaseModel):
    """The planner's output."""

    steps: list[str] = Field(description="Ordered, concrete steps that carry out the task.")


class Assessed(BaseModel):
    """Self-assessment fields (`metacognition.md` G1). Self-reported, so one signal among several."""

    confidence: float | None = Field(default=None, description="0 to 1; None when the model gave none.")
    assumptions: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)

    def assessment(self) -> dict[str, Any]:
        return {"confidence": self.confidence, "assumptions": self.assumptions, "unknowns": self.unknowns}


class AssessedPlan(Plan, Assessed):
    """The planner's output with --metacognition light or full."""


class Report(Assessed):
    """The executor's final output with --metacognition light or full."""

    summary: str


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


def parse_assessed_plan(text: str) -> AssessedPlan:
    body, fields = split_assessment(text)
    return AssessedPlan(steps=parse_plan(body).steps, **fields)


def parse_report(text: str) -> Report:
    body, fields = split_assessment(text)
    return Report(summary=body, **fields)


def build_planner(model: Model, policy: str, retries: int, assess: bool = False) -> Agent[None, Plan]:
    return Agent(
        model,
        output_type=TextOutput(parse_assessed_plan if assess else parse_plan),
        system_prompt=system_prompt("planner", policy, assess),
        retries=retries,
    )


def build_executor(
    model: Model,
    policy: str,
    retries: int,
    extra_tools: Sequence[Tool[ToolDeps]] = (),
    assess: bool = False,
    extras: str = "",
) -> Agent[ToolDeps, Any]:
    tools = [*file_tools(), *extra_tools]
    agent: Agent[ToolDeps, Any] = Agent(
        model,
        deps_type=ToolDeps,
        output_type=[TextOutput(parse_report) if assess else str, DeferredToolRequests],
        system_prompt=system_prompt("executor", policy, assess, extras),
        tools=tools,
        retries=retries,
    )
    names = "|".join(re.escape(tool.name) for tool in tools)
    written_call = re.compile(rf'"name"\s*:\s*"(?:{names})"')

    @agent.output_validator
    def calls_must_be_made_not_written(output: Any) -> Any:
        # Small models sometimes type a tool call out as JSON text instead of
        # making it. Nothing ran, so that reply is not a result.
        said = output.summary if isinstance(output, Report) else output
        if isinstance(said, str) and written_call.search(said):
            raise ModelRetry(
                "You wrote tool calls as text, so nothing was run. Make the tool calls "
                "themselves, one at a time, instead of describing them."
            )
        return output

    return agent


def executor_prompt(task: str, plan: list[str]) -> str:
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(plan, start=1))
    return f"Task:\n{task}\n\nPlan:\n{steps}"
