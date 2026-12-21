"""The writer's tools (`phase-08.md`): all read-only.

The writer reads the user's reference notes and earlier drafts. It has no
tool that writes: drafts are saved by the graph, under the thread's drafts
directory and nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from pydantic_ai import RunContext, Tool

from app.drafts import DraftError, Drafts
from app.workspace import PathEscape, resolve_inside

WRITING_TOOLS = ("list_references", "read_reference", "read_draft", "diff_drafts")


@dataclass
class WritingDeps:
    drafts: Drafts
    references: Path
    limit: int
    emit: Callable[[str, dict[str, Any]], Awaitable[Any]]


async def _done(deps: WritingDeps, tool: str, output: str, failed: bool = False) -> str:
    shown = output
    if len(output) > deps.limit:
        shown = output[: deps.limit] + f"\n[output truncated: showing {deps.limit} of {len(output)} characters]"
    await deps.emit("tool_result", {"tool": tool, "chars": len(output), "log": None, "preview": output[:600],
                                    **({"failed": True} if failed else {})})
    return shown


async def list_references(ctx: RunContext[WritingDeps]) -> str:
    """List the user's reference notes and style guides."""
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "list_references", "args": {}})
    root = deps.references
    if not root.is_dir():
        return await _done(deps, "list_references", "(there is no references directory)")
    names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    return await _done(deps, "list_references", "\n".join(names) or "(no reference files)")


async def read_reference(ctx: RunContext[WritingDeps], path: str) -> str:
    """Read one of the user's reference files.

    Args:
        path: Path relative to the references directory, as list_references shows it.
    """
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "read_reference", "args": {"path": path}})
    try:
        target = resolve_inside(deps.references, path)
    except PathEscape as exc:
        return await _done(deps, "read_reference", f"error: {exc}", failed=True)
    if not target.is_file():
        return await _done(deps, "read_reference", f"error: no such reference: {path}", failed=True)
    try:
        return await _done(deps, "read_reference", target.read_bytes().decode("utf-8"))
    except UnicodeDecodeError:
        return await _done(deps, "read_reference", f"error: {path} is not a UTF-8 text file", failed=True)


async def read_draft(ctx: RunContext[WritingDeps], version: int) -> str:
    """Read one saved version of the draft.

    Args:
        version: The version number: 1 for v1.md, 2 for v2.md, and so on.
    """
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "read_draft", "args": {"version": version}})
    try:
        return await _done(deps, "read_draft", deps.drafts.read(version))
    except DraftError as exc:
        return await _done(deps, "read_draft", f"error: {exc}", failed=True)


async def diff_drafts(ctx: RunContext[WritingDeps], a: int, b: int) -> str:
    """Show what changed between two saved versions of the draft, as a unified diff.

    Args:
        a: The earlier version number.
        b: The later version number.
    """
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "diff_drafts", "args": {"a": a, "b": b}})
    try:
        return await _done(deps, "diff_drafts", deps.drafts.diff(a, b))
    except DraftError as exc:
        return await _done(deps, "diff_drafts", f"error: {exc}", failed=True)


def writing_tools() -> list[Tool[WritingDeps]]:
    return [Tool(list_references), Tool(read_reference), Tool(read_draft), Tool(diff_drafts)]
