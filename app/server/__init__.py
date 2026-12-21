"""The web server (`ui.md` U1, U2; `deployment-and-api.md` R1). Started with `--ui` or `--deploy remote`."""

from __future__ import annotations

import asyncio
import socket
from dataclasses import dataclass
from typing import Any, Callable

import uvicorn

from app import auth
from app.graphs.coding import Runtime
from app.runs import RunManager
from app.server.app import create_app
from app.server.security import Security

LOCAL_ADDRESS = "127.0.0.1"
# Remote mode listens on every interface of its container. Only the bundled
# proxy is published by docker-compose.remote.yml, on port 443.
REMOTE_ADDRESS = "0.0.0.0"
DEFAULT_PORT = 8787


class BindRefused(Exception):
    """The server only ever binds to 127.0.0.1 in local mode."""


def check_bind(host: str, deploy: str = "local") -> str:
    if deploy == "remote" and host == REMOTE_ADDRESS:
        return host
    if host != LOCAL_ADDRESS:
        raise BindRefused(
            f"refusing to bind to {host!r}: the local UI only listens on {LOCAL_ADDRESS}"
        )
    return host


# Ports a browser refuses to open, whatever listens there (Chromium's restricted list, the part
# an operating system may hand out).
_BROWSER_BLOCKED = {6000, 6566, *range(6665, 6670), 6679, 6697, 10080}


def free_port() -> int:
    while True:
        with socket.socket() as sock:
            sock.bind((LOCAL_ADDRESS, 0))
            port = sock.getsockname()[1]
        if port not in _BROWSER_BLOCKED:
            return port


@dataclass
class Served:
    server: uvicorn.Server
    app: Any
    manager: RunManager
    security: Security
    keys: Any = None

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
            if self.keys is not None:
                await self.keys.close()


def build_server(
    runtime: Runtime, graph: Any, *, host: str = LOCAL_ADDRESS, port: int = DEFAULT_PORT, **app_kwargs: Any
) -> Served:
    settings = runtime.settings
    remote = settings.deploy == "remote"
    check_bind(host, settings.deploy)
    security = Security(port, public_url=settings.public_url if remote else None, local_user=settings.user_id)
    manager = RunManager(runtime, graph)
    keys = app_kwargs.pop("keys", None) or auth.KeyStore(settings.data_dir / "agent.sqlite")
    if remote and settings.auth_mode == "oidc" and "oidc" not in app_kwargs:
        app_kwargs["oidc"] = auth.Oidc(
            settings.oidc_issuer or "", settings.oidc_client_id or "", settings.oidc_client_secret or "",
            f"{settings.public_url}/auth/oidc/callback", transport=runtime.transport)
    app = create_app(runtime, graph, manager, security, keys=keys, **app_kwargs)
    return Served(make_uvicorn(app, host, port, settings.deploy), app, manager, security, keys)


def make_uvicorn(app: Any, host: str, port: int, deploy: str = "local") -> uvicorn.Server:
    config = uvicorn.Config(app, host=check_bind(host, deploy), port=port, log_level="warning", access_log=False,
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
    if runtime.settings.deploy == "remote":
        host = REMOTE_ADDRESS
    served = build_server(runtime, graph, host=host, port=port, **app_kwargs)
    if runtime.settings.deploy == "remote":
        write(f"Remote server ready on port {port}, behind the proxy at {runtime.settings.public_url}")
        write(f"Sign-in: {runtime.settings.auth_mode}. Users: {runtime.settings.users_file}")
    else:
        write("UI ready. Open this link once to sign in (it works a single time):")
        write(f"  {served.security.start_url()}")
    write("Press Ctrl+C to stop the server.")
    await served.run()
