"""File tools for the Coding agent.

All paths are confined to the thread's workspace. Read tools run inline;
write tools are approval-required, so the agent returns them as pending
calls and they run only after the gate has decided (`architecture.md` A3).
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from pydantic_ai import ModelRetry, RunContext, Tool

from app.config import Limits
from app.safety import ToolKind
from app.tools.patch import PatchError, apply_unified_diff
from app.workspace import PathEscape, atomic_write_bytes, resolve_inside

Emit = Callable[[str, dict[str, Any]], Awaitable[None]]

_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__"}
_MAX_SEARCH_LINES = 200
_LOG_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.log$")


@dataclass
class ToolDeps:
    """What tools need from the run they are part of."""

    workspace: Path
    logs: Path
    limits: Limits
    emit: Emit
    sandbox: Any = None  # app.sandbox.Sandbox; shell commands run only there
    emit_live: Any = None  # transient events: a command's output as it runs
    # Set by any tool that wrote files or ran a command (drives snapshots).
    changed: bool = False
    # Untrusted content that entered the thread during this node invocation.
    taint_sources: list[dict[str, Any]] = field(default_factory=list)
    # Long-term memory (`phase-08.md`): the store, whose it is, and whether the
    # thread was already tainted when this node started.
    memory: Any = None
    user_id: str = "local"
    thread_id: str | None = None
    tainted: bool = False
    first_taint: dict[str, Any] | None = None
    _log_seq: int = 0

    async def mark_untrusted(self, kind: str, ref: str) -> None:
        """Record that untrusted content entered the thread (A9)."""
        source = {"kind": kind, "ref": ref, "at": time.time()}
        self.taint_sources.append(source)
        await self.emit("taint", source)

    def next_log_name(self, tool: str) -> str:
        self.logs.mkdir(parents=True, exist_ok=True)
        while True:
            self._log_seq += 1
            name = f"{int(time.time())}-{self._log_seq:04d}-{tool}.log"
            if not (self.logs / name).exists():
                return name


def wrap_untrusted(text: str, source: str) -> str:
    """Delimit untrusted content before it is placed in a prompt."""
    return f'<untrusted_source ref="{source}">\n{text}\n</untrusted_source>'


def _inside(deps: ToolDeps, path: str) -> Path:
    try:
        return resolve_inside(deps.workspace, path)
    except PathEscape as exc:
        raise ModelRetry(f"path rejected: {exc}") from exc


def _rel(deps: ToolDeps, path: Path) -> str:
    return path.relative_to(deps.workspace.resolve()).as_posix()


async def finish_output(
    deps: ToolDeps, tool: str, output: str, *, truncate: bool = True, summary: bool = False,
    extra: dict[str, Any] | None = None,
) -> str:
    """Emit the result event and truncate an oversized output (A11)."""
    limit = deps.limits.tool_output_limit
    log_name: str | None = None
    shown = output
    if truncate and len(output) > limit:
        log_name = deps.next_log_name(tool)
        atomic_write_bytes(deps.logs / log_name, output.encode("utf-8"))
        shown = (
            output[:limit]
            + f"\n[output truncated: showing {limit} of {len(output)} characters. "
            + f'Full output saved as "{log_name}"; read it with read_log.]'
        )
    data: dict[str, Any] = {"tool": tool, "chars": len(output), "log": log_name,
                            "preview": output[:600]}
    data.update(extra or {})
    if summary:
        # Write tools return a one-line outcome; show it rather than its length.
        data["summary"] = output
    await deps.emit("tool_result", data)
    return shown


# --- read tools ------------------------------------------------------------


async def read_file(ctx: RunContext[ToolDeps], path: str) -> str:
    """Read a text file from the workspace.

    Args:
        path: Path relative to the workspace root.
    """
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "read_file", "args": {"path": path}})
    target = _inside(deps, path)
    if not target.is_file():
        return await finish_output(deps, "read_file", f"error: no such file: {path}")
    try:
        text = target.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return await finish_output(deps, "read_file", f"error: {path} is not a UTF-8 text file")
    return await finish_output(deps, "read_file", text)


async def list_files(ctx: RunContext[ToolDeps], path: str = ".") -> str:
    """List the files under a directory of the workspace, recursively.

    Args:
        path: Directory relative to the workspace root. Defaults to the root.
    """
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "list_files", "args": {"path": path}})
    target = _inside(deps, path)
    if not target.is_dir():
        return await finish_output(deps, "list_files", f"error: no such directory: {path}")
    found: list[str] = []
    for root, dirs, files in os.walk(target):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for name in sorted(files):
            found.append(_rel(deps, Path(root) / name))
    return await finish_output(deps, "list_files", "\n".join(sorted(found)) or "(no files)")


def _search_python(root: Path, target: Path, pattern: str) -> str:
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"error: invalid pattern: {exc}"
    files: list[Path] = []
    if target.is_file():
        files = [target]
    else:
        for base, dirs, names in os.walk(target):
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
            files.extend(Path(base) / n for n in names)
    hits: list[str] = []
    for file in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        try:
            text = file.read_bytes().decode("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        rel = file.relative_to(root).as_posix()
        for number, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                hits.append(f"{rel}:{number}:{line}")
    return "\n".join(hits)


async def _search_ripgrep(rg: str, root: Path, target: Path, pattern: str) -> str:
    args = [rg, "--no-heading", "--line-number", "--color", "never", "--no-config",
            "--no-ignore", "--hidden", "--sort", "path"]
    for skipped in sorted(_SKIP_DIRS):
        args += ["-g", f"!{skipped}"]
    rel_target = target.relative_to(root).as_posix() or "."
    args += ["-e", pattern, "--", rel_target]
    proc = await asyncio.create_subprocess_exec(
        *args, cwd=root, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    out, err = await proc.communicate()
    if proc.returncode == 1:  # ripgrep: no matches
        return ""
    if proc.returncode != 0:
        return "error: invalid pattern: " + err.decode("utf-8", "replace").strip()
    lines = []
    for line in out.decode("utf-8", "replace").splitlines():
        path, sep, rest = line.partition(":")
        path = path.replace("\\", "/")
        if path.startswith("./"):
            path = path[2:]
        lines.append(f"{path}{sep}{rest}")
    return "\n".join(lines)


async def search_workspace(deps: ToolDeps, pattern: str, path: str = ".", *, backend: str = "auto") -> str:
    """Search with ripgrep when it is on PATH, otherwise in pure Python.

    Both backends return `path:line:text` lines sorted by path.
    """
    target = _inside(deps, path)
    root = deps.workspace.resolve()
    if not target.exists():
        return f"error: no such path: {path}"
    rg = shutil.which("rg") if backend in ("auto", "ripgrep") else None
    if backend == "ripgrep" and rg is None:
        raise RuntimeError("ripgrep is not on PATH")
    if rg is not None:
        result = await _search_ripgrep(rg, root, target, pattern)
    else:
        result = await asyncio.to_thread(_search_python, root, target, pattern)
    if result.startswith("error:"):
        return result
    lines = result.splitlines()
    if not lines:
        return "(no matches)"
    if len(lines) > _MAX_SEARCH_LINES:
        extra = len(lines) - _MAX_SEARCH_LINES
        lines = lines[:_MAX_SEARCH_LINES] + [f"[{extra} more matches not shown; narrow the pattern]"]
    return "\n".join(lines)


async def search(ctx: RunContext[ToolDeps], pattern: str, path: str = ".") -> str:
    """Search file contents in the workspace with a regular expression.

    Args:
        pattern: Regular expression to search for.
        path: File or directory relative to the workspace root.
    """
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "search", "args": {"pattern": pattern, "path": path}})
    return await finish_output(deps, "search", await search_workspace(deps, pattern, path))


async def read_log(ctx: RunContext[ToolDeps], name: str, offset: int = 0, length: int = 0) -> str:
    """Read a saved tool output that was truncated in the conversation.

    Args:
        name: The log name given in the truncation notice.
        offset: Character offset to start from.
        length: Number of characters to return; 0 means everything from the offset.
    """
    deps = ctx.deps
    await deps.emit(
        "tool_call", {"tool": "read_log", "args": {"name": name, "offset": offset, "length": length}}
    )
    if not _LOG_NAME.match(name):
        raise ModelRetry("invalid log name: use the name given in the truncation notice")
    target = deps.logs / name
    if not target.is_file():
        return await finish_output(deps, "read_log", f"error: no such log: {name}", truncate=False)
    text = target.read_bytes().decode("utf-8")
    start = max(offset, 0)
    page = text[start : start + length] if length > 0 else text[start:]
    end = start + len(page)
    if end < len(text):
        page += f"\n[log continues: {len(text) - end} characters remain; next offset is {end}]"
    # The log text is returned as asked for; it is never truncated again.
    return await finish_output(deps, "read_log", page, truncate=False)


# --- write tools (approval-required) ---------------------------------------


async def write_file(ctx: RunContext[ToolDeps], path: str, content: str) -> str:
    """Create or overwrite a text file in the workspace.

    Args:
        path: Path relative to the workspace root.
        content: The complete new content of the file.
    """
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "write_file", "args": {"path": path, "content": content}})
    target = _inside(deps, path)
    if target.is_dir():
        raise ModelRetry(f"{path} is a directory")
    atomic_write_bytes(target, content.encode("utf-8"))
    deps.changed = True
    return await finish_output(deps, "write_file", f"wrote {len(content)} characters to {_rel(deps, target)}", summary=True)


async def apply_patch(ctx: RunContext[ToolDeps], path: str, diff: str) -> str:
    """Change an existing file by applying a unified diff to it.

    Args:
        path: Path of the file to change, relative to the workspace root.
        diff: A unified diff for that one file, with '@@' hunk headers.
    """
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "apply_patch", "args": {"path": path, "diff": diff}})
    target = _inside(deps, path)
    if not target.is_file():
        raise ModelRetry(f"cannot patch {path}: no such file")
    original = target.read_bytes().decode("utf-8")
    try:
        updated = apply_unified_diff(original, diff)
    except PatchError as exc:
        raise ModelRetry(f"the diff does not apply to {path}: {exc}") from exc
    atomic_write_bytes(target, updated.encode("utf-8"))
    deps.changed = True
    return await finish_output(deps, "apply_patch", f"patched {_rel(deps, target)}", summary=True)


# --- registry --------------------------------------------------------------

# The kind of every tool, used by the approval decision. A tool that is not
# listed is treated as a write.
TOOL_KINDS: dict[str, ToolKind] = {
    "read_file": "read",
    "list_files": "read",
    "search": "read",
    "read_log": "read",
    "write_file": "write",
    "apply_patch": "write",
    "run_shell": "shell",
    # Memory writes follow the same rule as file writes (A8).
    "save_memory": "memory_write",
    "delete_memory": "memory_write",
    # Research (`phase-07.md`): these only read, and what they read is untrusted.
    "web_search": "read",
    "fetch_page": "read",
    "arxiv_search": "read",
    "scholar_search": "read",
}


def tool_kind(name: str) -> ToolKind:
    return TOOL_KINDS.get(name, "write")


def file_tools() -> list[Tool[ToolDeps]]:
    return [
        Tool(read_file),
        Tool(list_files),
        Tool(search),
        Tool(read_log),
        Tool(write_file, requires_approval=True),
        Tool(apply_patch, requires_approval=True),
    ]
