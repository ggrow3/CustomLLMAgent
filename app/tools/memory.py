"""The memory tools (`phase-08.md`, `architecture.md` A8, A9).

Both are approval-required tools: whether a human is asked is decided in code
from the safety tier and the taint flag, as for file writes. A memory saved
by a thread that has read untrusted content is stored as tainted.
"""

from __future__ import annotations

from pydantic_ai import ModelRetry, RunContext, Tool

from app.memory import MEMORIES
from app.tools.files import ToolDeps, finish_output


async def save_memory(ctx: RunContext[ToolDeps], text: str) -> str:
    """Save a note to long-term memory. It is recalled in later sessions when it is relevant.

    Args:
        text: What to remember, as one self-contained note.
    """
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "save_memory", "args": {"text": text}})
    if deps.memory is None:
        return await finish_output(deps, "save_memory", "error: memory is not available in this run", summary=True)
    tainted = deps.tainted or bool(deps.taint_sources)
    source = deps.first_taint or (deps.taint_sources[0] if deps.taint_sources else None)
    try:
        saved = await deps.memory.save_memory(
            deps.user_id, text, tainted=tainted, thread_id=deps.thread_id, taint_source=source)
    except ValueError as exc:
        raise ModelRetry(str(exc)) from exc
    await deps.emit("memory", {"action": "saved", "id": saved["id"], "text": saved["text"], "tainted": tainted})
    note = " It is marked as tainted: this thread has read untrusted content." if tainted else ""
    return await finish_output(deps, "save_memory", f"saved memory {saved['id']}.{note}", summary=True)


async def delete_memory(ctx: RunContext[ToolDeps], memory_id: str) -> str:
    """Delete a note from long-term memory.

    Args:
        memory_id: The id of the memory, as shown when it was saved or recalled.
    """
    deps = ctx.deps
    await deps.emit("tool_call", {"tool": "delete_memory", "args": {"memory_id": memory_id}})
    if deps.memory is None:
        return await finish_output(deps, "delete_memory", "error: memory is not available in this run", summary=True)
    if not await deps.memory.delete(deps.user_id, MEMORIES, memory_id.strip()):
        return await finish_output(deps, "delete_memory", f"error: no memory {memory_id}", summary=True)
    await deps.emit("memory", {"action": "deleted", "id": memory_id.strip()})
    return await finish_output(deps, "delete_memory", f"deleted memory {memory_id.strip()}", summary=True)


def memory_tools() -> list[Tool[ToolDeps]]:
    return [Tool(save_memory, requires_approval=True), Tool(delete_memory, requires_approval=True)]
