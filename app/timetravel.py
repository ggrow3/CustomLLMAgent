"""Rewind and fork (`architecture.md` A6).

Both work the same way: a past checkpoint is copied to become the newest
checkpoint of a thread (the same thread for rewind, a new one for fork), and
the workspace is made equal to the snapshot that checkpoint recorded.
"""

from __future__ import annotations

import asyncio
import copy
import uuid
from typing import Any

from langgraph.checkpoint.base.id import uuid6

from app.graphs.coding import Runtime
from app.snapshots import restore, set_ref
from app.state import empty_cost
from app.workspace import validate_id


class TimeTravelError(Exception):
    """The requested rewind or fork cannot be done."""


def _config(thread_id: str, checkpoint_id: str | None = None) -> dict[str, Any]:
    configurable: dict[str, Any] = {"thread_id": thread_id, "checkpoint_ns": ""}
    if checkpoint_id:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


async def list_checkpoints(graph: Any, thread_id: str) -> list[dict[str, Any]]:
    """A thread's checkpoints, newest first."""
    rows = []
    async for snap in graph.aget_state_history(_config(thread_id)):
        rows.append(
            {
                "checkpoint_id": snap.config["configurable"]["checkpoint_id"],
                "step": snap.metadata.get("step"),
                "next": list(snap.next),
                "status": snap.values.get("status"),
                "snapshot_sha": snap.values.get("snapshot_sha"),
                # What the thread had spent when this checkpoint was written.
                "cost": snap.values.get("cost") or empty_cost(),
                "steps": snap.values.get("step_count", 0),
                "tainted": bool(snap.values.get("tainted_by_untrusted")),
                "created": snap.created_at,
            }
        )
    return rows


async def _find(runtime: Runtime, thread_id: str, checkpoint_id: str):
    """The checkpoint in this thread, or in an ancestor at or before the fork."""
    saver = runtime.saver
    found = await saver.aget_tuple(_config(thread_id, checkpoint_id))
    if found is not None:
        return found
    info = await runtime.threads.get(thread_id)
    limit: str | None = None
    while info is not None and info.parent:
        # Only the part of an ancestor's history that this thread grew from.
        limit = info.parent_checkpoint if limit is None else min(limit, info.parent_checkpoint or limit)
        found = await saver.aget_tuple(_config(info.parent, checkpoint_id))
        if found is not None:
            if limit is not None and checkpoint_id > limit:
                raise TimeTravelError(
                    f"checkpoint {checkpoint_id} of thread {info.parent!r} is later than the fork point"
                )
            return found
        info = await runtime.threads.get(info.parent)
    raise TimeTravelError(f"thread {thread_id!r} has no checkpoint {checkpoint_id!r}")


async def _place(runtime: Runtime, source: Any, thread_id: str, changes: dict[str, Any]) -> str:
    """Copy a checkpoint to the head of `thread_id`, with some values replaced."""
    checkpoint = copy.deepcopy(source.checkpoint)
    checkpoint["id"] = str(uuid6(clock_seq=-1))
    checkpoint["channel_values"].update(changes)
    metadata = {**source.metadata, "source": "fork", "parents": {}}
    await runtime.saver.aput(_config(thread_id), checkpoint, metadata, checkpoint["channel_versions"])
    return checkpoint["id"]


async def rewind(runtime: Runtime, graph: Any, thread_id: str, checkpoint_id: str) -> dict[str, Any]:
    """Put a thread's graph state and files back to a checkpoint.

    Money already spent is not given back: the thread's spend is counted from
    its events, which are never rewound.
    """
    head = await graph.aget_state(_config(thread_id))
    if not head.values:
        raise TimeTravelError(f"no thread {thread_id!r}")
    source = await _find(runtime, thread_id, checkpoint_id)
    values = source.checkpoint["channel_values"]
    sha = values.get("snapshot_sha")
    workspace = runtime.paths(thread_id).workspace
    if sha:
        await asyncio.to_thread(restore, runtime.settings.data_dir, sha, workspace)
        await asyncio.to_thread(set_ref, runtime.settings.data_dir, thread_id, sha)
    # A new epoch, so steps that run again report their events again.
    new_id = await _place(runtime, source, thread_id, {"epoch": head.values.get("epoch", 0) + 1})
    await runtime.bus.emit(
        thread_id, "rewind", {"checkpoint_id": checkpoint_id, "new_checkpoint_id": new_id, "sha": sha}
    )
    return {"thread_id": thread_id, "checkpoint_id": new_id, "snapshot_sha": sha}


async def fork(
    runtime: Runtime, graph: Any, parent_id: str, checkpoint_id: str, new_id: str | None = None,
    *, mix: str | None = None,
) -> dict[str, Any]:
    """Start a new thread from a checkpoint of an existing one.

    The new thread gets its own workspace directory under DATA_DIR, filled
    from the checkpoint's snapshot, and its cost starts at zero. The parent
    thread and its files are not touched.

    With `mix`, the new thread runs on that mix instead of its parent's: the
    same step can be replayed on other models. The mix is resolved first, so
    every guard is applied before anything is created.
    """
    source = await _find(runtime, parent_id, checkpoint_id)
    if mix is not None:
        runtime.mix(mix)  # ConfigError when the mix is unknown or breaks a guard
    new_id = validate_id(new_id or uuid.uuid4().hex[:12], "thread id")
    if (await graph.aget_state(_config(new_id))).values:
        raise TimeTravelError(f"thread {new_id!r} already exists")
    parent = await runtime.threads.get(parent_id)
    inherited: dict[str, Any] = {}
    if parent is not None:
        # A fork keeps its parent's guards and limits; it never starts looser.
        inherited = {"safety": parent.safety, "content_policy": parent.content_policy,
                     "task": parent.task, "limits": parent.limits, "mode": parent.mode,
                     "style": parent.style, "from_thread": parent.from_thread, "mix": parent.mix,
                     "metacognition": parent.metacognition}
    changes: dict[str, Any] = {"cost": empty_cost(), "epoch": 0}
    if mix is not None:
        inherited["mix"] = mix
        # Positions are indexes into the old mix's ladders: every role starts at its own model.
        changes |= {"mix": mix, "ladder_position": {}}
    # A fork belongs to whoever owns the thread it was forked from.
    owner = parent.user_id if parent is not None else runtime.user_of(parent_id)
    runtime.owners[new_id] = owner
    await runtime.threads.register(
        new_id, owner, parent=parent_id, parent_checkpoint=checkpoint_id, **inherited
    )
    if inherited.get("metacognition") is not None:
        runtime.thread_meta[new_id] = dict(inherited["metacognition"])
    sha = source.checkpoint["channel_values"].get("snapshot_sha")
    workspace = runtime.paths(new_id).workspace
    if sha:
        await asyncio.to_thread(restore, runtime.settings.data_dir, sha, workspace)
        await asyncio.to_thread(set_ref, runtime.settings.data_dir, new_id, sha)
    placed = await _place(runtime, source, new_id, changes)
    await runtime.bus.emit(
        new_id, "fork", {"parent": parent_id, "checkpoint_id": checkpoint_id, "sha": sha,
                         **({"mix": mix} if mix is not None else {})}
    )
    return {"thread_id": new_id, "checkpoint_id": placed, "snapshot_sha": sha, "workspace": str(workspace)}
