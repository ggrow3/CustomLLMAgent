"""Command-line entry point and the run loop.

    agent --mode coding "add a hello function to hello.py"
    agent --thread-id <id> --resume
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

from dotenv import dotenv_values
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic_ai.models import Model

from app.config import ConfigError, NotAvailableYet, Settings, load_settings
from app.events import EventBus, cli_printer
from app.graphs import Graphs
from app.graphs.coding import AWAITING_APPROVAL, Runtime, build_coding_graph
from app.graphs.research import build_research_graph
from app.graphs.writing import build_writing_graph
from app import policy, telemetry
from app.mcp import McpHub
from app.memory import HttpEmbedder, MemoryStore
from app.tools.cache import CACHE_FILE, Cache
from app.tools.web import Web
from app.llm_factory import allowed_hosts, build_endpoint_model, build_judge_model
from app.sandbox import SandboxError
from app.calibration import Calibration
from app.server import DEFAULT_PORT, BindRefused, serve
from app.events import format_cost
from app.runs import PAUSED, STOPPED, Approver, UsageError, run_thread  # noqa: F401 - re-exported
from app.threads import ThreadStore, WorkspaceLocked
from app.timetravel import TimeTravelError, fork, list_checkpoints, rewind
from app.workspace import ThreadPaths, validate_id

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
    postgres = settings.postgres_uri if settings.db_backend == "postgres" else None
    if postgres:
        # Checkpoints and the memory store are in Postgres; its tables are set
        # up here. The event record and everything else stay in DATA_DIR.
        from app.pgstore import open_saver

        checkpoints: Any = open_saver(postgres, settings.data_dir)
    else:
        checkpoints = AsyncSqliteSaver.from_conn_string(str(db_path))
    async with (
        checkpoints as saver,
        EventBus(db_path) as bus,
        ThreadStore(db_path) as threads,
        Cache(settings.data_dir / CACHE_FILE, settings.web.cache_ttl_hours) as cache,
    ):
        if printer is not None:
            bus.subscribe(cli_printer(printer))
        # One allowlist for model traffic: the endpoint and the ladder hosts.
        # With a mix, the mix's own allowlist applies instead (A10).
        hosts = allowed_hosts(settings)
        inner = runtime_kwargs.get("transport")
        if "ladder_models" not in runtime_kwargs:
            runtime_kwargs["ladder_models"] = [
                build_endpoint_model(endpoint, allowed=hosts, local_only=settings.local_only, inner=inner)
                for endpoint in settings.ladder]
        if runtime_kwargs.get("judge_model") is None and settings.judge is not None:
            runtime_kwargs["judge_model"] = build_judge_model(settings.judge)
        # A test may hand in its own embedding model.
        embedder = runtime_kwargs.pop("embedder", None)
        given_embedder = embedder is not None
        given = model is not None
        if model is None and settings.mix is None:
            model = build_endpoint_model(settings.endpoint, allowed=hosts, local_only=settings.local_only,
                                         inner=inner)
        runtime = Runtime(
            settings=settings,
            model=model,
            given_model=given,
            bus=bus,
            saver=saver,
            threads=threads,
            **runtime_kwargs,
        )
        policy.configure(settings.policy_file)
        runtime.mix()  # the active mix is resolved now: a broken guard stops the start
        own_calibration = runtime.calibration is None
        if own_calibration:
            runtime.calibration = await Calibration(db_path).__aenter__()
        own_memory = runtime.memory is None
        if own_memory:
            if embedder is None and settings.embed is not None:
                embedder = HttpEmbedder(settings.embed.base_url, settings.embed.model, settings.embed.api_key,
                                        local_only=settings.local_only)
            runtime.memory = await MemoryStore(db_path, embedder, postgres_uri=postgres).__aenter__()
        own_mcp = runtime.mcp is None
        if own_mcp:
            # The servers of config/mcp.json that a mode enables are started now.
            runtime.mcp = await McpHub.from_file(settings.mcp_file).__aenter__()
        own_web = runtime.web is None
        if own_web:
            runtime.web = Web(settings.web, cache, no_web=settings.no_web)
        elif getattr(runtime.web, "cache", None) is None:
            runtime.web.cache = cache  # a test's client, on this run's cache
        # Traces go to the local Phoenix when PHOENIX_URL is set (app/telemetry.py).
        tracing = telemetry.from_settings(settings) if telemetry.active() is None else None
        if tracing is not None:
            tracing.start()
        try:
            builders = {"coding": build_coding_graph, "research": build_research_graph,
                        "writing": build_writing_graph}
            yield runtime, Graphs(runtime, {
                "coding": build_coding_graph(runtime, saver),
                "research": build_research_graph(runtime, saver),
                "writing": build_writing_graph(runtime, saver),
            }, builders)
        finally:
            if tracing is not None:
                await asyncio.to_thread(tracing.stop)  # sends what is still queued
            if own_web:
                await runtime.web.close()
            if own_mcp:
                await runtime.mcp.__aexit__(None, None, None)
            if own_memory:
                await runtime.memory.__aexit__(None, None, None)
            if own_calibration:
                await runtime.calibration.__aexit__(None, None, None)
            for client in runtime._clients.values():
                await client.aclose()
            if embedder is not None and not given_embedder:
                await embedder.close()


# --- the CLI approval prompt -----------------------------------------------


def cli_approver(
    read: Callable[[str], str] = input, write: Callable[[str], None] = print
) -> Approver:
    """Ask on the terminal: approve, reject or edit each pending call."""

    async def approve(calls: list[dict[str, Any]]) -> dict[str, dict[str, Any]] | None:
        decisions: dict[str, dict[str, Any]] = {}
        for call in calls:
            if call.get("kind") == "question":
                # The Monitor's question. An empty line leaves the run paused.
                for item in call["args"].get("unknowns") or []:
                    write(f"  unknown: {item}")
                refused = call["args"].get("refusal")
                ask = "  your answer (or 'stop' to end the run): "
                if refused:
                    # The reply, exactly as the model gave it.
                    write(f"  reply from {refused['model']} ({refused['verdict']} refusal: {refused['reason']}):")
                    for line in str(refused["text"]).splitlines() or [""]:
                        write("  | " + line)
                    ask = "  your answer ('accept' to use the reply as it is, 'stop' to end the run): "
                try:
                    said = (await asyncio.to_thread(read, ask)).strip()
                except EOFError:
                    said = ""
                if not said:
                    write("  no answer: the run stays paused (continue with --resume)")
                    return None
                if refused and said.lower() == "accept":
                    decisions[call["tool_call_id"]] = {"decision": "accept"}
                    continue
                decisions[call["tool_call_id"]] = (
                    {"decision": "stop"} if said.lower() == "stop" else {"decision": "answer", "answer": said})
                continue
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
_LATER_VALUE_FLAGS: tuple[str, ...] = ()
_LATER_SWITCHES: tuple[str, ...] = ()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent", description="Local-first agent system.")
    parser.add_argument("task", nargs="?", help="what the agent should do")
    parser.add_argument("--mode", default="coding", help="coding (default), research or writing")
    parser.add_argument("--style", help="writing: a style from config/styles.yaml")
    parser.add_argument("--from-thread", metavar="THREAD_ID",
                        help="writing and coding: start from another thread's research brief (untrusted)")
    parser.add_argument("--clear-memory", action="store_true",
                        help="delete this user's memories and lessons")
    parser.add_argument("--no-web", action="store_true",
                        help="research makes no search or fetch request")
    parser.add_argument("--safety", default="safe", help="safe (default), sandboxed or autonomous")
    parser.add_argument("--confirm-autonomous", action="store_true",
                        help="required with --safety autonomous")
    parser.add_argument("--content-policy", default="open")
    parser.add_argument("--metacognition", default="light",
                        help="light (default): self-assessment and the Monitor; off: neither; "
                             "full: also a critic call before each risky step")
    parser.add_argument("--mix", help="the model mix from config/mixes.yaml (also AGENT_MIX); "
                                      "with --fork: the mix the new thread runs on")
    parser.add_argument("--require-zdr", action="store_true",
                        help="use only endpoints marked `zdr: true`")
    parser.add_argument("--thread-id")
    parser.add_argument("--user-id", default="local")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--follow-up", action="store_true",
                        help="send the prompt to --thread-id, which has ended: it continues in the same "
                             "thread, with its files, tier and switches")
    parser.add_argument("--workspace", help="work in this existing directory (one thread at a time)")
    parser.add_argument("--rewind", metavar="CHECKPOINT_ID",
                        help="put --thread-id back to a checkpoint, files included")
    parser.add_argument("--fork", metavar="CHECKPOINT_ID",
                        help="start a new thread from a checkpoint of --thread-id")
    parser.add_argument("--list-threads", action="store_true",
                        help="list threads; with --thread-id, list its checkpoints too")
    parser.add_argument("--ui", action="store_true", help="serve the local web UI")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port for --ui")
    parser.add_argument("--env-file", default=".env", help="settings file (default: .env)")
    parser.add_argument("--deploy", default="local",
                        help="local (default): this machine only. remote: a server that users sign in to; "
                             "needs Postgres, TLS and AUTH_MODE")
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
        "mode": (("coding", "research", "writing"), ()),
        "safety": (("safe", "sandboxed", "autonomous"), ()),
        "content_policy": (("open", "custom"), ()),
        "metacognition": (("off", "light", "full"), ()),
        "deploy": (("local", "remote"), ()),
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
    if args.deploy == "remote" and args.safety == "autonomous":
        raise UsageError("--safety autonomous is disabled with --deploy remote: the loosest tier there is sandboxed")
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
            env, safety=args.safety, content_policy=args.content_policy, user_id=args.user_id,
            metacognition=args.metacognition, no_web=args.no_web,
            # With --fork, --mix names the new thread's mix, not this process's.
            mix=None if args.fork else args.mix, require_zdr=args.require_zdr, deploy=args.deploy,
        )
        if args.deploy == "remote":
            if args.task or args.resume or args.rewind or args.fork or args.list_threads or args.clear_memory:
                raise UsageError("--deploy remote starts the server; runs are started by signed-in users "
                                 "and API keys")
            args.ui = True
        thread_id = args.thread_id or uuid.uuid4().hex[:12]
        ThreadPaths(settings.data_dir, settings.user_id, thread_id)  # validates both IDs
        for flag in ("resume", "rewind", "fork"):
            if getattr(args, flag) and not args.thread_id:
                raise UsageError(f"--{flag} needs --thread-id")

        async with open_runtime(settings, model=model, printer=write) as (runtime, graph):
            if args.ui:
                if args.task or args.resume or args.rewind or args.fork:
                    raise UsageError("--ui starts the server; start and control runs from the browser")
                await serve(runtime, graph, port=args.port, write=write)
                return 0
            if args.list_threads:
                await print_threads(runtime, graph, write, args.thread_id)
                return 0
            if args.clear_memory:
                if args.task or args.resume or args.rewind or args.fork:
                    raise UsageError("--clear-memory is used by itself")
                removed = await runtime.memory.clear(settings.user_id)
                write(f"memory cleared for user {settings.user_id}: {removed} memory and lesson item(s) deleted")
                return 0
            if args.rewind or args.fork:
                info = await runtime.threads.get(thread_id)
                if info is not None and info.workspace is not None:
                    runtime.bindings[thread_id] = info.workspace
                if args.rewind:
                    await rewind(runtime, graph, thread_id, args.rewind)
                    write(f"rewound: continue with  agent --thread-id {thread_id} --resume")
                else:
                    made = await fork(runtime, graph, thread_id, args.fork, mix=args.mix)
                    onto = f" on mix {args.mix}" if args.mix else ""
                    write(f"forked: new thread {made['thread_id']}{onto} in {made['workspace']}")
                    write(f"continue with  agent --thread-id {made['thread_id']} --resume")
                return 0
            approver_inner = cli_approver(read, write)
            values = await run_thread(
                runtime,
                graph,
                thread_id,
                task=args.task,
                resume=args.resume,
                follow_up=args.follow_up,
                approver=approver_inner,
                workspace=Path(args.workspace) if args.workspace else None,
                mode=args.mode,
                style=args.style,
                from_thread=args.from_thread,
            )
    except asyncio.CancelledError:
        # Ctrl+C. run_thread has already recorded the stop; this is the same
        # path the UI's stop button takes.
        if not args.ui:
            write(f"stopped: continue with  agent --thread-id {thread_id} --resume")
        return 130
    except (ConfigError, UsageError, ValueError, WorkspaceLocked, TimeTravelError, SandboxError,
            BindRefused, OSError) as exc:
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
            # Line-buffered, so the start link shows at once when output is piped.
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    async def main() -> int:
        # Ctrl+C (and Ctrl+Break on Windows) cancel the running task. That is
        # the one stop path: the UI's stop button cancels the same task.
        task, loop = asyncio.current_task(), asyncio.get_running_loop()
        assert task is not None

        def stop(*_: object) -> None:
            loop.call_soon_threadsafe(task.cancel)

        for name in ("SIGINT", "SIGBREAK", "SIGTERM"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), stop)
        return await run_cli(sys.argv[1:])

    runner = asyncio.Runner()
    try:
        code = runner.run(main())
    except (KeyboardInterrupt, asyncio.CancelledError):
        code = 130
    # The runner is deliberately not closed: closing waits for worker threads,
    # and one may be blocked for ever in the approval prompt's input().
    sys.stdout.flush()
    sys.stderr.flush()
    # Leave at once: a thread may still be blocked reading the approval prompt.
    os._exit(code)


if __name__ == "__main__":
    cli()
