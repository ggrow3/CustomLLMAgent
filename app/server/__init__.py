"""The local web server (`ui.md` U1, U2). Started with `--ui`."""

from __future__ import annotations

import asyncio
import socket
from dataclasses import dataclass
from typing import Any, Callable

import uvicorn

from app.graphs.coding import Runtime
from app.runs import RunManager
from app.server.app import create_app
from app.server.security import Security

LOCAL_ADDRESS = "127.0.0.1"
DEFAULT_PORT = 8787


class BindRefused(Exception):
    """The server only ever binds to 127.0.0.1 in local mode."""


def check_bind(host: str) -> str:
    if host != LOCAL_ADDRESS:
        raise BindRefused(
            f"refusing to bind to {host!r}: the local UI only listens on {LOCAL_ADDRESS}"
        )
    return host


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind((LOCAL_ADDRESS, 0))
        return sock.getsockname()[1]


@dataclass
class Served:
    server: uvicorn.Server
    app: Any
    manager: RunManager
    security: Security

    async def run(self, ready: "asyncio.Event | None" = None) -> None:
        """Serve until cancelled or told to exit, then stop the runs."""
        task = asyncio.create_task(self.server.serve())
        try:
            while not self.server.started and not task.done():
                await asyncio.sleep(0.02)
            if ready is not None:
                ready.set()
            while not task.done():
                if self.server.should_exit:
                    self.app.state.closing.set()
                await asyncio.wait([task], timeout=0.1)
            await task
        finally:
            # Open event streams end themselves, so shutdown does not wait on them.
            self.app.state.closing.set()
            self.server.should_exit = True
            await asyncio.gather(task, return_exceptions=True)
            await self.manager.close()


def build_server(
    runtime: Runtime, graph: Any, *, host: str = LOCAL_ADDRESS, port: int = DEFAULT_PORT, **app_kwargs: Any
) -> Served:
    check_bind(host)
    security = Security(port)
    manager = RunManager(runtime, graph)
    app = create_app(runtime, graph, manager, security, **app_kwargs)
    return Served(make_uvicorn(app, host, port), app, manager, security)


def make_uvicorn(app: Any, host: str, port: int) -> uvicorn.Server:
    config = uvicorn.Config(app, host=check_bind(host), port=port, log_level="warning", access_log=False,
                            timeout_graceful_shutdown=2)
    server = uvicorn.Server(config)
    # The caller owns Ctrl+C (app.main cancels the task that runs this).
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    return server


async def serve(
    runtime: Runtime,
    graph: Any,
    *,
    host: str = LOCAL_ADDRESS,
    port: int = DEFAULT_PORT,
    write: Callable[[str], None] = print,
    **app_kwargs: Any,
) -> None:
    """Run the server until cancelled."""
    served = build_server(runtime, graph, host=host, port=port, **app_kwargs)
    write("UI ready. Open this link once to sign in (it works a single time):")
    write(f"  {served.security.start_url()}")
    write("Press Ctrl+C to stop the server.")
    await served.run()
