"""Per-thread directories, path confinement and atomic writes.

Every thread has its own workspace, drafts, artifacts and logs under
`DATA_DIR/<user_id>/` (`core.md` C6). File tools are confined to the thread's
workspace (`architecture.md` A6). Snapshots, rewind and fork arrive in
Phase 2.
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class PathEscape(Exception):
    """A path would leave the directory a tool is confined to."""


def validate_id(value: str, what: str) -> str:
    """Thread and user IDs become directory names, so they are restricted."""
    if not _ID.match(value) or ".." in value:
        raise ValueError(
            f"invalid {what} {value!r}: use 1-64 letters, digits, '_', '-' or '.', "
            "starting with a letter or digit"
        )
    return value


@dataclass(frozen=True)
class ThreadPaths:
    data_dir: Path
    user_id: str
    thread_id: str
    # Set when the thread is bound to an existing directory (--workspace).
    bound_workspace: Path | None = None

    def __post_init__(self) -> None:
        validate_id(self.user_id, "user id")
        validate_id(self.thread_id, "thread id")

    @property
    def db(self) -> Path:
        return self.data_dir / "agent.sqlite"

    @property
    def user_dir(self) -> Path:
        return self.data_dir / self.user_id

    @property
    def workspace(self) -> Path:
        if self.bound_workspace is not None:
            return self.bound_workspace
        return self.user_dir / "workspaces" / self.thread_id

    @property
    def drafts(self) -> Path:
        return self.user_dir / "drafts" / self.thread_id

    @property
    def artifacts(self) -> Path:
        return self.user_dir / "artifacts" / self.thread_id

    @property
    def logs(self) -> Path:
        return self.user_dir / "logs" / self.thread_id

    def ensure(self) -> "ThreadPaths":
        for directory in (self.workspace, self.drafts, self.artifacts, self.logs):
            directory.mkdir(parents=True, exist_ok=True)
        return self


def resolve_inside(root: Path, relative: str) -> Path:
    """Resolve `relative` under `root`, or raise `PathEscape`.

    Rejects absolute paths (POSIX or Windows style, including drive-relative
    ones), `..` components, and anything that resolves outside the root after
    symlinks and junctions are followed.
    """
    if not isinstance(relative, str) or not relative.strip():
        raise PathEscape("path is empty")
    if "\x00" in relative:
        raise PathEscape("path contains a null byte")
    win, posix = PureWindowsPath(relative), PurePosixPath(relative)
    if win.is_absolute() or posix.is_absolute() or win.drive or win.root:
        raise PathEscape(f"absolute paths are not allowed: {relative!r}")
    if ".." in win.parts or ".." in posix.parts:
        raise PathEscape(f"'..' is not allowed: {relative!r}")

    root_real = root.resolve()
    candidate = (root_real / relative).resolve()
    if candidate != root_real and root_real not in candidate.parents:
        raise PathEscape(f"path leaves the workspace: {relative!r}")
    return candidate


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write `data` to `path` so that an interruption leaves either the old
    file or the new one, never a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
