"""The container runner (`architecture.md` A7).

Every shell command runs in an ephemeral Docker container: no network unless
the command is network-enabled, a read-only root filesystem, and one mount,
the thread's workspace. Nothing here ever runs a command on the host.
"""

from __future__ import annotations

import asyncio
import codecs
import os
import uuid
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Awaitable, Callable

DEFAULT_IMAGE = "agent-sandbox:latest"
MOUNT_POINT = "/workspace"
DOCKERFILE_DIR = Path(__file__).resolve().parent.parent / "sandbox"


class SandboxError(Exception):
    """The sandbox could not be used (Docker missing, image build failed...)."""


@dataclass(frozen=True)
class SandboxResult:
    exit_code: int
    output: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


def mount_source(path: Path | str) -> str:
    """A host directory as Docker Desktop expects it in `--mount source=`.

    Windows paths are made absolute and written with forward slashes
    (`C:/Users/me/my work`). The value is passed as one argument, so spaces
    need no quoting. A comma or a double quote cannot be expressed in the
    `--mount` syntax and is refused.
    """
    text = str(path)
    if os.name == "nt" or PureWindowsPath(text).drive:
        resolved = str(Path(text).resolve()) if os.name == "nt" else text
        if resolved.startswith("\\\\?\\"):
            resolved = resolved[4:]
        text = resolved.replace("\\", "/")
    else:
        text = str(Path(text).resolve())
    if "," in text or '"' in text:
        raise SandboxError(f"a workspace path with a comma or a quote cannot be mounted: {text!r}")
    return text


def docker_args(
    image: str, workspace: Path | str, command: str, *, network: bool, name: str,
    memory: str = "2g", pids: int = 512,
) -> list[str]:
    """The full `docker run` command line for one shell command."""
    return [
        "docker", "run", "--rm", "--name", name,
        "--network", "bridge" if network else "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,exec,size=512m",
        "--mount", f"type=bind,source={mount_source(workspace)},target={MOUNT_POINT}",
        "--workdir", MOUNT_POINT,
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--memory", memory,
        "--pids-limit", str(pids),
        image,
        "bash", "-c", command,
    ]


async def _exec(*args: str, timeout: float | None = None) -> tuple[int, str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *args, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
    except FileNotFoundError as exc:
        raise SandboxError("Docker is not installed (the `docker` command was not found)") from exc
    out, _ = await asyncio.wait_for(proc.communicate(), timeout)
    return proc.returncode or 0, out.decode("utf-8", "replace")


async def docker_running() -> bool:
    try:
        code, _ = await _exec("docker", "info", "--format", "{{.ServerVersion}}", timeout=20)
    except (SandboxError, asyncio.TimeoutError):
        return False
    return code == 0


class Sandbox:
    """Runs commands in containers of one image."""

    def __init__(self, image: str = DEFAULT_IMAGE, timeout: float = 120.0) -> None:
        self.image = image
        self.timeout = timeout
        self._ready = False
        self._lock = asyncio.Lock()

    async def ensure_image(self) -> None:
        """Check Docker is up and the image exists; build it if it is missing."""
        async with self._lock:
            if self._ready:
                return
            if not await docker_running():
                raise SandboxError(
                    "Docker is not running. Start Docker Desktop; shell commands only run in the sandbox."
                )
            code, _ = await _exec("docker", "image", "inspect", self.image, "--format", "{{.Id}}")
            if code != 0:
                if not (DOCKERFILE_DIR / "Dockerfile").is_file():
                    raise SandboxError(f"sandbox image {self.image!r} is missing and there is no Dockerfile")
                code, out = await _exec("docker", "build", "-t", self.image, str(DOCKERFILE_DIR), timeout=1800)
                if code != 0:
                    raise SandboxError(f"building the sandbox image failed:\n{out[-2000:]}")
            self._ready = True

    async def run(
        self, command: str, workspace: Path, *, network: bool = False, timeout: float | None = None,
        on_output: Callable[[str], Awaitable[None]] | None = None,
    ) -> SandboxResult:
        """Run one command. `on_output` receives the output as it is produced."""
        await self.ensure_image()
        workspace.mkdir(parents=True, exist_ok=True)
        name = f"agent-sbx-{uuid.uuid4().hex[:12]}"
        args = docker_args(self.image, workspace, command, network=network, name=name)
        limit = timeout or self.timeout
        proc = await asyncio.create_subprocess_exec(
            *args, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        pieces: list[str] = []
        decoder = codecs.getincrementaldecoder("utf-8")("replace")

        async def read() -> None:
            assert proc.stdout is not None
            while True:
                chunk = await proc.stdout.read(4096)
                text = decoder.decode(chunk, final=not chunk)
                if text:
                    pieces.append(text)
                    if on_output is not None:
                        await on_output(text)
                if not chunk:
                    break
            await proc.wait()

        try:
            await asyncio.wait_for(read(), limit)
        except asyncio.TimeoutError:
            await _exec("docker", "kill", name, timeout=30)
            await proc.wait()
            return SandboxResult(124, "".join(pieces) + f"\n[command stopped after {limit:g} seconds]",
                                 timed_out=True)
        except asyncio.CancelledError:
            await asyncio.shield(_exec("docker", "kill", name, timeout=30))
            raise
        return SandboxResult(proc.returncode or 0, "".join(pieces))
