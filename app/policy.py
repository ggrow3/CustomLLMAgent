"""Content policy and system prompts (`models-and-content.md` M1).

In the `open` policy the system prompt holds the role's instructions and
nothing else: no content restrictions, no disclaimers, no refusal
instructions, and no "you are uncensored" persuasion. Tool schemas are sent
by the model API alongside it.
"""

from __future__ import annotations

from app.config import NotAvailableYet
from app.metacognition import ASSESSMENT_INSTRUCTIONS

ROLE_INSTRUCTIONS: dict[str, str] = {
    "planner": (
        "You are the planner for a coding agent. Read the task and break it into "
        "a short, ordered list of concrete steps. Another agent carries the steps "
        "out; it can list, read, search, write and patch files in a workspace, and "
        "run bash commands there. Every item the user asked for must appear "
        "as a step. Reply with a numbered list, one step per line, and nothing else."
    ),
    "executor": (
        "You are the executor for a coding agent. Carry out the plan in the "
        "workspace using the tools provided. Read before you change. Make each "
        "change with a tool call. run_shell runs a bash command in a container whose "
        "working directory is the workspace. When a tool result says its output was "
        "truncated, use read_log to see the rest if you need it. When the plan is "
        "complete, reply with a short summary of what you changed."
    ),
}

POLICIES = ("open", "custom")


def system_prompt(role: str, policy: str = "open", assess: bool = False) -> str:
    """The static index-0 system prompt for a role.

    With `assess`, the role is also asked for its self-assessment lines
    (`metacognition.md` G1). That is an output format, not a content rule.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown content policy: {policy!r}")
    if policy == "custom":
        raise NotAvailableYet("--content-policy custom")
    text = ROLE_INSTRUCTIONS[role]
    if assess:
        text = text.removesuffix(", and nothing else.") + ("." if text.endswith(", and nothing else.") else "")
        text += ASSESSMENT_INSTRUCTIONS
    return text
