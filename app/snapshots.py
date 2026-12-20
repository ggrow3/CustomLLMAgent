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
from pathlib import Path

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


def ensure_shadow(data_dir: Path) -> Path:
    repo = shadow_repo(data_dir)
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
    return repo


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
