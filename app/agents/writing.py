"""The Writing agents: outliner, writer and critic (`phase-08.md`)."""

from __future__ import annotations

import re
from typing import Any

from pydantic_ai import Agent, ModelRetry, TextOutput
from pydantic_ai.models import Model

from app.agents.coding import parse_plan
from app.policy import system_prompt
from app.tools.writing import WritingDeps, writing_tools


def build_outliner(model: Model, policy: str, retries: int) -> Agent[None, Any]:
    return Agent(model, output_type=TextOutput(parse_plan), system_prompt=system_prompt("outliner", policy),
                 retries=retries)


def _piece(text: str) -> str:
    if not text.strip():
        raise ModelRetry("The reply was empty. Reply with the text of the piece.")
    return text.strip() + "\n"


def build_writer(model: Model, policy: str, retries: int, with_tools: bool = True) -> Agent[WritingDeps, str]:
    # A reply that starts from a prefill cannot be a tool call, so on a model
    # with a writer prefill (M8) the writer works without its read-only tools.
    return Agent(model, deps_type=WritingDeps, output_type=TextOutput(_piece),
                 system_prompt=system_prompt("writer", policy), tools=writing_tools() if with_tools else [],
                 retries=retries)


def build_critic(model: Model, policy: str, retries: int) -> Agent[None, str]:
    # No tools: the critic sees the style, the brief and the draft, and nothing else.
    return Agent(model, output_type=str, system_prompt=system_prompt("critic", policy), retries=retries)


def brief_block(task: str, handed_over: str | None) -> str:
    """The brief a piece is written to: the user's task, and a research brief when one was handed over."""
    text = f"Brief:\n{task}"
    if handed_over:
        text += f"\n\nMaterial handed over with the brief:\n{handed_over}"
    return text


def outline_prompt(task: str, style_spec: str) -> str:
    return f"{brief_block(task, None)}\n\nStyle specification:\n{style_spec}"


def _outline(outline: list[str]) -> str:
    return "\n".join(f"{n}. {point}" for n, point in enumerate(outline, start=1)) or "(no outline)"


def draft_prompt(task: str, style_spec: str, outline: list[str]) -> str:
    return (f"{brief_block(task, None)}\n\nStyle specification:\n{style_spec}\n\nOutline:\n{_outline(outline)}\n\n"
            "Write the piece.")


def revise_prompt(task: str, style_spec: str, outline: list[str], version: int, draft: str,
                  issues: list[str]) -> str:
    listed = "\n".join(f"- {issue}" for issue in issues)
    return (f"{brief_block(task, None)}\n\nStyle specification:\n{style_spec}\n\nOutline:\n{_outline(outline)}\n\n"
            f"Current draft (version {version}):\n<draft>\n{draft.rstrip()}\n</draft>\n\n"
            f"The critic found these problems:\n{listed}\n\nRewrite the whole piece so that each one is fixed.")


def user_revise_prompt(task: str, style_spec: str, version: int, draft: str, edited: bool, note: str | None) -> str:
    """The user's own edit and note. They are the user's words: trusted, and given as they are."""
    whose = ("The user edited the draft by hand. This is their version; keep their changes"
             if edited else "Current draft")
    asked = f"The user's note for this revision:\n{note}\n\n" if note else ""
    return (f"{brief_block(task, None)}\n\nStyle specification:\n{style_spec}\n\n"
            f"{whose} (version {version}):\n<draft>\n{draft.rstrip()}\n</draft>\n\n{asked}"
            "Rewrite the whole piece, doing what the user asks and keeping what they wrote.")


def critic_prompt(style_spec: str, task: str, handed_over: str | None, draft: str) -> str:
    return (f"Style specification:\n{style_spec}\n\n{brief_block(task, handed_over)}\n\n"
            f"Draft:\n<draft>\n{draft.rstrip()}\n</draft>")


def parse_critique(text: str) -> tuple[str | None, list[str]]:
    """(verdict, issues). The verdict is 'accept', 'revise' or None when the reply gave none."""
    verdict = None
    found = re.search(r"^\s*\**VERDICT\**\s*:\**\s*(accept|revise)\b", text, re.I | re.M)
    if found:
        verdict = found.group(1).lower()
    issues = []
    for line in text.splitlines():
        match = re.match(r"^\s*[-*]?\s*\**ISSUE\**\s*:\**\s*(.+)$", line, re.I)
        if match and match.group(1).strip():
            issues.append(" ".join(match.group(1).split()))
    if verdict is None and issues:
        verdict = "revise"
    return verdict, issues
