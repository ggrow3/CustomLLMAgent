"""Command-line entry point and the run loop.

    agent --mode coding "add a hello function to hello.py"
    agent --thread-id <id> --resume
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

from dotenv import dotenv_values
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic_ai.models import Model

from app.config import ConfigError, NotAvailableYet, Settings, load_settings
from app.events import EventBus, cli_printer
from app.graphs.coding import AWAITING_APPROVAL, Runtime, build_coding_graph
from app.llm_factory import build_endpoint_model
from app.sandbox import SandboxError
from app.events import format_cost
from app.snapshots import snapshot as take_snapshot
from app.state import initial_state
from app.threads import ThreadStore, WorkspaceLocked
from app.timetravel import TimeTravelError, fork, list_checkpoints, rewind
from app.workspace import ThreadPaths, validate_id

# An approver receives the pending calls and returns a decision per call, or
# None to leave the run paused.
Approver = Callable[[list[dict[str, Any]]], Awaitable[dict[str, dict[str, Any]] | None]]


class UsageError(Exception):
    """The command line cannot be carried out as given."""


# --- the run loop ----------------------------------------------------------


@asynccontextmanager
async def open_runtime(
    settings: Settings,
    *,
    model: Model | None = None,
    printer: Callable[[str], None] | None = None,
    **runtime_kwargs: Any,
) -> AsyncIterator[tuple[Runtime, Any]]:
    """Open the checkpointer and the event store, and build the graph."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    db_path = settings.data_dir / "agent.sqlite"
    async with (
        AsyncSqliteSaver.from_conn_string(str(db_path)) as saver,
        EventBus(db_path) as bus,
        ThreadStore(db_path) as threads,
    ):
        if printer is not None:
            bus.subscribe(cli_printer(printer))
        runtime = Runtime(
            settings=settings,
            model=model or build_endpoint_model(settings.endpoint),
            bus=bus,
            saver=saver,
            threads=threads,
            **runtime_kwargs,
        )
        yield runtime, build_coding_graph(runtime, saver)


def _pending_calls(snapshot: Any) -> list[dict[str, Any]] | None:
    for task in snapshot.tasks:
        for pending in task.interrupts:
            return pending.value["calls"]
    return None


async def run_thread(
    runtime: Runtime,
    graph: Any,
    thread_id: str,
    *,
    task: str | None = None,
    resume: bool = False,
    approver: Approver | None = None,
    workspace: Path | None = None,
) -> dict[str, Any]:
    """Start or resume a thread and drive it until it ends or stays paused.

    Returns the final state values.
    """
    validate_id(thread_id, "thread id")
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await graph.aget_state(config)
    exists = bool(snapshot.values)

    if resume:
        if not exists:
            raise UsageError(f"no thread {thread_id!r} to resume")
        if not snapshot.next:
            raise UsageError(
                f"thread {thread_id!r} has ended with status "
                f"{snapshot.values.get('status')!r}; there is nothing to resume"
            )
        if workspace is not None:
            raise UsageError("--workspace is set when a thread starts and cannot be changed")
        graph_input: Any = None
        info = await runtime.threads.get(thread_id)
        if info is not None and info.workspace is not None:
            runtime.bindings[thread_id] = info.workspace
    else:
        if exists:
            raise UsageError(f"thread {thread_id!r} already exists; continue it with --resume")
        if not task:
            raise UsageError("a task is required to start a run")
        info = await runtime.threads.register(thread_id, runtime.settings.user_id, workspace=workspace)
        if info.workspace is not None:
            runtime.bindings[thread_id] = info.workspace
        # The starting point for rewind: the files as they are before the run.
        baseline = await asyncio.to_thread(
            take_snapshot, runtime.settings.data_dir, thread_id,
            runtime.paths(thread_id).workspace, message="start",
        )
        graph_input = initial_state(task, snapshot_sha=baseline)

    runtime.paths(thread_id)
    await runtime.bus.emit(
        thread_id,
        "run_start",
        {"mode": "coding", "safety": runtime.settings.safety, "resumed": resume},
    )

    # A thread resumed at an approval pause goes straight back to the prompt.
    pending = _pending_calls(snapshot) if resume else None
    while True:
        if pending is None:
            await graph.ainvoke(graph_input, config)
            snapshot = await graph.aget_state(config)
            pending = _pending_calls(snapshot)
            if pending is None:
                break
        decisions = await approver(pending) if approver is not None else None
        if decisions is None:
            break  # stays paused; `--resume` picks it up
        graph_input = Command(resume=decisions)
        pending = None

    values = dict(snapshot.values)
    await runtime.bus.emit(
        thread_id,
        "run_end",
        {
            "status": values.get("status"),
            "steps": values.get("step_count", 0),
            # What was really spent, which a rewind does not reduce.
            "cost": await runtime.threads.spent(thread_id),
            "tainted": bool(values.get("tainted_by_untrusted")),
        },
    )
    return values


# --- the CLI approval prompt -----------------------------------------------


def cli_approver(
    read: Callable[[str], str] = input, write: Callable[[str], None] = print
) -> Approver:
    """Ask on the terminal: approve, reject or edit each pending call."""

    async def approve(calls: list[dict[str, Any]]) -> dict[str, dict[str, Any]] | None:
        decisions: dict[str, dict[str, Any]] = {}
        for call in calls:
            while True:
                try:
                    answer = (await asyncio.to_thread(read, "  [a]pprove, [r]eject or [e]dit? ")).strip().lower()
                except EOFError:
                    write("  no answer: the run stays paused (continue with --resume)")
                    return None
                if answer in ("a", "approve", "y", "yes"):
                    decisions[call["tool_call_id"]] = {"decision": "approve"}
                    break
                if answer in ("r", "reject", "n", "no"):
                    try:
                        why = (await asyncio.to_thread(read, "  reason (optional): ")).strip()
                    except EOFError:
                        why = ""
                    decisions[call["tool_call_id"]] = {"decision": "reject", "message": why}
                    break
                if answer in ("e", "edit"):
                    write("  current arguments: " + json.dumps(call["args"], ensure_ascii=False))
                    try:
                        raw = await asyncio.to_thread(read, "  new arguments as JSON: ")
                        args = json.loads(raw)
                    except EOFError:
                        return None
                    except json.JSONDecodeError as exc:
                        write(f"  not valid JSON ({exc.msg}); try again")
                        continue
                    if not isinstance(args, dict):
                        write("  the arguments must be a JSON object; try again")
                        continue
                    decisions[call["tool_call_id"]] = {"decision": "edit", "args": args}
                    break
                write("  please answer a, r or e")
        return decisions

    return approve


# --- argument parsing ------------------------------------------------------

# Flags that belong to later phases. They are recognised so that using one
# gives a clear "not available yet" instead of an argparse error.
_LATER_VALUE_FLAGS = ("--mix", "--metacognition", "--deploy", "--style", "--from-thread")
_LATER_SWITCHES = ("--require-zdr", "--no-web", "--clear-memory", "--ui")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent", description="Local-first agent system.")
    parser.add_argument("task", nargs="?", help="what the agent should do")
    parser.add_argument("--mode", default="coding")
    parser.add_argument("--safety", default="safe", help="safe (default), sandboxed or autonomous")
    parser.add_argument("--confirm-autonomous", action="store_true",
                        help="required with --safety autonomous")
    parser.add_argument("--content-policy", default="open")
    parser.add_argument("--thread-id")
    parser.add_argument("--user-id", default="local")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workspace", help="work in this existing directory (one thread at a time)")
    parser.add_argument("--rewind", metavar="CHECKPOINT_ID",
                        help="put --thread-id back to a checkpoint, files included")
    parser.add_argument("--fork", metavar="CHECKPOINT_ID",
                        help="start a new thread from a checkpoint of --thread-id")
    parser.add_argument("--list-threads", action="store_true",
                        help="list threads; with --thread-id, list its checkpoints too")
    parser.add_argument("--env-file", default=".env", help="settings file (default: .env)")
    for flag in _LATER_VALUE_FLAGS:
        parser.add_argument(flag, default=None, help=argparse.SUPPRESS)
    for flag in _LATER_SWITCHES:
        parser.add_argument(flag, action="store_true", default=False, help=argparse.SUPPRESS)
    return parser


def check_flags_available(args: argparse.Namespace) -> None:
    """Reject flags and values that later phases introduce."""
    for flag in (*_LATER_VALUE_FLAGS, *_LATER_SWITCHES):
        if getattr(args, flag[2:].replace("-", "_")):
            raise NotAvailableYet(flag)
    allowed = {
        "mode": (("coding",), ("research", "writing")),
        "safety": (("safe", "sandboxed", "autonomous"), ()),
        "content_policy": (("open",), ("custom",)),
    }
    for name, (now, later) in allowed.items():
        value = getattr(args, name)
        flag = "--" + name.replace("_", "-")
        if value in later:
            raise NotAvailableYet(f"{flag} {value}")
        if value not in now:
            raise UsageError(f"{flag}: unknown value {value!r}")
    if args.safety == "autonomous" and not args.confirm_autonomous:
        raise UsageError(
            "--safety autonomous runs every write and command without asking; "
            "add --confirm-autonomous to accept that"
        )
    if args.confirm_autonomous and args.safety != "autonomous":
        raise UsageError("--confirm-autonomous only applies to --safety autonomous")


async def print_threads(runtime: Runtime, graph: Any, write: Callable[[str], None], thread_id: str | None) -> None:
    threads = await runtime.threads.all(runtime.settings.user_id)
    if not threads:
        write("no threads")
    for info in threads:
        state = await graph.aget_state({"configurable": {"thread_id": info.thread_id}})
        spent = await runtime.threads.spent(info.thread_id)
        where = str(info.workspace) if info.workspace else "(own directory)"
        parent = f" forked-from={info.parent}" if info.parent else ""
        write(
            f"{info.thread_id}  status={state.values.get('status')}{parent}  "
            f"tokens in={spent['tokens_in']} out={spent['tokens_out']}  "
            f"spent={format_cost(spent)}  workspace={where}"
        )
    if thread_id:
        write(f"checkpoints of {thread_id} (newest first):")
        for row in await list_checkpoints(graph, thread_id):
            write(
                f"  {row['checkpoint_id']}  step={row['step']}  next={','.join(row['next']) or '-'}  "
                f"status={row['status']}  files={str(row['snapshot_sha'])[:12]}"
            )


async def run_cli(
    argv: list[str],
    *,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
    model: Model | None = None,
) -> int:
    """Run the CLI. Returns the process exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)

    try:
        check_flags_available(args)
        env_file = Path(args.env_file)
        env = dict(os.environ)
        if env_file.is_file():
            # As with python-dotenv, a real environment variable wins.
            from_file = {k: v for k, v in dotenv_values(env_file).items() if v is not None}
            env = {**from_file, **env}
        settings = load_settings(
            env, safety=args.safety, content_policy=args.content_policy, user_id=args.user_id
        )
        thread_id = args.thread_id or uuid.uuid4().hex[:12]
        ThreadPaths(settings.data_dir, settings.user_id, thread_id)  # validates both IDs
        for flag in ("resume", "rewind", "fork"):
            if getattr(args, flag) and not args.thread_id:
                raise UsageError(f"--{flag} needs --thread-id")

        async with open_runtime(settings, model=model, printer=write) as (runtime, graph):
            if args.list_threads:
                await print_threads(runtime, graph, write, args.thread_id)
                return 0
            if args.rewind or args.fork:
                info = await runtime.threads.get(thread_id)
                if info is not None and info.workspace is not None:
                    runtime.bindings[thread_id] = info.workspace
                if args.rewind:
                    await rewind(runtime, graph, thread_id, args.rewind)
                    write(f"rewound: continue with  agent --thread-id {thread_id} --resume")
                else:
                    made = await fork(runtime, graph, thread_id, args.fork)
                    write(f"forked: new thread {made['thread_id']} in {made['workspace']}")
                    write(f"continue with  agent --thread-id {made['thread_id']} --resume")
                return 0
            approver_inner = cli_approver(read, write)
            values = await run_thread(
                runtime,
                graph,
                thread_id,
                task=args.task,
                resume=args.resume,
                approver=approver_inner,
                workspace=Path(args.workspace) if args.workspace else None,
            )
    except (ConfigError, UsageError, ValueError, WorkspaceLocked, TimeTravelError, SandboxError) as exc:
        write(f"error: {exc}")
        return 2

    status = values.get("status")
    if status == AWAITING_APPROVAL:
        write(f"paused: continue with  agent --thread-id {thread_id} --resume")
        return 0
    if values.get("result"):
        write(str(values["result"]))
    return 0 if status == "done" else 1


def cli() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(asyncio.run(run_cli(sys.argv[1:])))


if __name__ == "__main__":
    cli()
