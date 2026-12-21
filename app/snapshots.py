"""Workspace snapshots in a shadow git repository (`architecture.md` A6).

One bare repository at `DATA_DIR/snapshots.git` holds every thread's
snapshots, one ref per thread (`refs/threads/<thread_id>`).

Snapshots are written and read with git plumbing only: file contents go in
and come out as raw blobs, so no line-ending or attribute filter ever touches
them, and the workspace's own `.git` and `.gitignore` are never consulted.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from app.workspace import atomic_write_bytes, validate_id

DEFAULT_IGNORE: tuple[str, ...] = (".git", ".venv", "node_modules", "__pycache__")
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


class SnapshotError(Exception):
    """A git command on the shadow repository failed."""


def shadow_repo(data_dir: Path) -> Path:
    return data_dir / "snapshots.git"


def thread_ref(thread_id: str) -> str:
    return f"refs/threads/{validate_id(thread_id, 'thread id')}"


def _git(repo: Path, *args: str, stdin: bytes | None = None, env: dict[str, str] | None = None) -> bytes:
    # GIT_DIR is always the shadow repo. No work tree is ever given to git:
    # files are passed to it by absolute path or as raw bytes.
    full_env = {**os.environ, "GIT_DIR": str(repo), "GIT_CONFIG_NOSYSTEM": "1", **(env or {})}
    for name in ("GIT_WORK_TREE", "GIT_INDEX_FILE"):
        if not env or name not in env:
            full_env.pop(name, None)
    proc = subprocess.run(["git", *args], input=stdin, capture_output=True, env=full_env, cwd=repo)
    if proc.returncode != 0:
        raise SnapshotError(f"git {' '.join(args[:2])} failed: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout


# Snapshots run in worker threads, and the server reads the repo from others:
# the first use must create and configure it exactly once.
_shadow_lock = threading.Lock()


def ensure_shadow(data_dir: Path) -> Path:
    repo = shadow_repo(data_dir)
    with _shadow_lock:
        _create_shadow(repo)
    return repo


def _create_shadow(repo: Path) -> None:
    if not (repo / "HEAD").is_file():
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "--bare", "--quiet", str(repo)], check=True, capture_output=True)
        for key, value in (
            ("core.autocrlf", "false"),
            ("core.longpaths", "true"),
            ("core.safecrlf", "false"),
            ("gc.auto", "0"),
            ("user.name", "agent"),
            ("user.email", "agent@localhost"),
            ("commit.gpgsign", "false"),
        ):
            _git(repo, "config", key, value)


def _walk(workspace: Path, ignore: tuple[str, ...]) -> list[str]:
    """Relative POSIX paths of every regular file, skipping ignored names."""
    found: list[str] = []
    root = str(workspace)
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ignore and not os.path.islink(os.path.join(base, d))]
        for name in files:
            full = os.path.join(base, name)
            if name in ignore or os.path.islink(full) or not os.path.isfile(full):
                continue
            found.append(os.path.relpath(full, root).replace(os.sep, "/"))
    return sorted(found)


def current(data_dir: Path, thread_id: str) -> str | None:
    repo = ensure_shadow(data_dir)
    try:
        return _git(repo, "rev-parse", "--verify", "--quiet", thread_ref(thread_id)).decode().strip()
    except SnapshotError:
        return None


def snapshot(
    data_dir: Path,
    thread_id: str,
    workspace: Path,
    *,
    message: str = "snapshot",
    ignore: tuple[str, ...] = DEFAULT_IGNORE,
) -> str:
    """Record the workspace's files and return the commit SHA.

    When nothing differs from the thread's last snapshot, that snapshot's SHA
    is returned and no commit is made.
    """
    repo = ensure_shadow(data_dir)
    paths = _walk(workspace, ignore)

    tree = EMPTY_TREE
    if paths:
        absolute = "\n".join(str(workspace / p) for p in paths) + "\n"
        shas = _git(
            repo, "hash-object", "-w", "--no-filters", "--stdin-paths", stdin=absolute.encode("utf-8")
        ).decode().split()
        entries = b"".join(f"100644 {sha}\t{path}\0".encode("utf-8") for sha, path in zip(shas, paths))
        fd, index = tempfile.mkstemp(prefix="index-", dir=repo)
        os.close(fd)
        os.unlink(index)
        try:
            env = {"GIT_INDEX_FILE": index}
            _git(repo, "update-index", "-z", "--index-info", stdin=entries, env=env)
            tree = _git(repo, "write-tree", env=env).decode().strip()
        finally:
            if os.path.exists(index):
                os.unlink(index)

    parent = current(data_dir, thread_id)
    if parent and _git(repo, "rev-parse", f"{parent}^{{tree}}").decode().strip() == tree:
        return parent
    args = ["commit-tree", tree, "-m", message]
    if parent:
        args += ["-p", parent]
    sha = _git(repo, *args).decode().strip()
    _git(repo, "update-ref", thread_ref(thread_id), sha)
    return sha


def _tree_files(repo: Path, sha: str) -> dict[str, str]:
    """Map of path -> blob SHA for a snapshot."""
    out = _git(repo, "ls-tree", "-r", "-z", sha)
    files: dict[str, str] = {}
    for entry in out.split(b"\0"):
        if entry:
            meta, path = entry.split(b"\t", 1)
            files[path.decode("utf-8")] = meta.split()[2].decode()
    return files


def _read_blobs(repo: Path, shas: list[str]) -> dict[str, bytes]:
    if not shas:
        return {}
    out = _git(repo, "cat-file", "--batch", stdin=("\n".join(shas) + "\n").encode())
    blobs: dict[str, bytes] = {}
    pos = 0
    for sha in shas:
        end = out.index(b"\n", pos)
        size = int(out[pos:end].split()[2])
        blobs[sha] = out[end + 1 : end + 1 + size]
        pos = end + 1 + size + 1
    return blobs


def restore(
    data_dir: Path, sha: str, workspace: Path, *, ignore: tuple[str, ...] = DEFAULT_IGNORE
) -> None:
    """Make the workspace's files equal to a snapshot.

    Files in the snapshot are written back byte for byte; files that are not
    in it are deleted. Ignored names are never touched.
    """
    repo = ensure_shadow(data_dir)
    wanted = _tree_files(repo, sha)
    workspace.mkdir(parents=True, exist_ok=True)

    for path in _walk(workspace, ignore):
        if path not in wanted:
            (workspace / path).unlink()

    blobs = _read_blobs(repo, sorted(set(wanted.values())))
    for path, blob_sha in wanted.items():
        target = workspace / path
        data = blobs[blob_sha]
        if not (target.is_file() and target.read_bytes() == data):
            atomic_write_bytes(target, data)

    # Remove directories the deletions left empty (never ignored ones).
    for base, dirs, _files in os.walk(workspace, topdown=False):
        for name in dirs:
            full = Path(base) / name
            if name not in ignore and not any(part in ignore for part in full.relative_to(workspace).parts):
                try:
                    full.rmdir()
                except OSError:
                    pass


def set_ref(data_dir: Path, thread_id: str, sha: str) -> None:
    _git(ensure_shadow(data_dir), "update-ref", thread_ref(thread_id), sha)


# --- reading snapshots (the UI's checkpoint and result views) ----------------


def files_at(data_dir: Path, sha: str) -> list[dict[str, Any]]:
    """The files of a snapshot: path and size, sorted by path."""
    out = _git(ensure_shadow(data_dir), "ls-tree", "-r", "-l", "-z", sha)
    files = []
    for entry in out.split(b"\0"):
        if entry:
            meta, path = entry.split(b"\t", 1)
            size = meta.split()[3].decode()
            files.append({"path": path.decode("utf-8"), "size": int(size) if size.isdigit() else 0})
    return sorted(files, key=lambda f: f["path"])


def read_file_at(data_dir: Path, sha: str, path: str) -> bytes:
    """One file as it was in a snapshot."""
    repo = ensure_shadow(data_dir)
    blob = _tree_files(repo, sha).get(path)
    if blob is None:
        raise SnapshotError(f"no file {path!r} in that snapshot")
    return _read_blobs(repo, [blob])[blob]


def root_of(data_dir: Path, sha: str) -> str:
    """The first snapshot in the history that leads to `sha`."""
    return _git(ensure_shadow(data_dir), "rev-list", "--max-parents=0", sha).decode().split()[-1]


def diff(data_dir: Path, old: str | None, new: str) -> list[dict[str, Any]]:
    """What changed between two snapshots, as files with hunks."""
    text = _git(
        ensure_shadow(data_dir), "-c", "core.quotepath=false", "diff", "--no-color", "--no-ext-diff",
        "--no-renames", "-U3", old or EMPTY_TREE, new,
    ).decode("utf-8", "replace")
    return parse_diff(text)


def parse_diff(text: str) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    current_file: dict[str, Any] | None = None
    hunk: dict[str, Any] | None = None
    for line in text.splitlines():
        if line.startswith("diff --git "):
            # `diff --git a/<path> b/<path>`; without renames both paths are equal.
            body = line[len("diff --git a/"):]
            path = body[: (len(body) - 3) // 2]
            current_file = {"path": path, "status": "modified", "binary": False, "hunks": [],
                            "added": 0, "removed": 0}
            files.append(current_file)
            hunk = None
        elif current_file is None:
            continue
        elif hunk is None and line.startswith("new file mode"):
            current_file["status"] = "added"
        elif hunk is None and line.startswith("deleted file mode"):
            current_file["status"] = "deleted"
        elif hunk is None and line.startswith("Binary files"):
            current_file["binary"] = True
        elif line.startswith("@@"):
            new_part = line.split("+", 1)[1].split(" ", 1)[0]
            start, _, count = new_part.partition(",")
            hunk = {"header": line, "new_start": int(start), "new_count": int(count or 1), "lines": []}
            current_file["hunks"].append(hunk)
        elif hunk is not None and line[:1] in ("+", "-", " ", "\\"):
            hunk["lines"].append(line)
            if line.startswith("+"):
                current_file["added"] += 1
            elif line.startswith("-"):
                current_file["removed"] += 1
    return files


def blame(data_dir: Path, sha: str, path: str) -> list[str]:
    """For each line of a file in a snapshot, the snapshot that introduced it."""
    out = _git(ensure_shadow(data_dir), "blame", "--porcelain", sha, "--", path).decode("utf-8", "replace")
    commits: list[str] = []
    for line in out.splitlines():
        head = line.split(" ")
        if len(head) >= 3 and len(head[0]) == 40 and head[1].isdigit() and head[2].isdigit():
            commits.append(head[0])
    return commits


def last_change(data_dir: Path, old: str | None, new: str, path: str) -> str | None:
    """The latest snapshot after `old`, up to `new`, that changed a path."""
    span = f"{old}..{new}" if old else new
    out = _git(ensure_shadow(data_dir), "log", "-1", "--format=%H", span, "--", path).decode().strip()
    return out or None


def tree_of(data_dir: Path, sha: str) -> str:
    """The content hash of a snapshot: equal for two snapshots with the same files."""
    return _git(ensure_shadow(data_dir), "rev-parse", f"{sha}^{{tree}}").decode().strip()
