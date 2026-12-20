# Custom LLM Agent

A local-first agent that plans and carries out coding tasks with a model of
your choice, behind explicit approval gates. The full design is in `spec/`.

Built so far: Phases 1 and 2 (command line only).

## Setup

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), git, and Docker
Desktop (shell commands only ever run in a container).

```powershell
python -m uv sync
Copy-Item .env.example .env   # then set BASE_URL, MODEL, CONTEXT_WINDOW
```

Any OpenAI-compatible endpoint works. The model must support tool calling.

## Running

```powershell
python -m uv run agent "add a function that reverses a string, with a test"
python -m uv run agent --thread-id <id> --resume
python -m uv run agent --list-threads
python -m uv run agent --list-threads --thread-id <id>      # also lists checkpoints
python -m uv run agent --thread-id <id> --rewind <checkpoint_id>
python -m uv run agent --thread-id <id> --fork <checkpoint_id>
python -m uv run agent --workspace C:\path\to\project "fix the failing test"
```

At an approval prompt you can approve, reject (with a reason the model is
given), or edit the call's arguments before it runs.

## Safety tiers

| `--safety` | File writes and shell commands |
|---|---|
| `safe` (default) | ask every time |
| `sandboxed` | run without asking, until untrusted content enters the thread; then ask every time |
| `autonomous` | never ask; needs `--confirm-autonomous` |

In every tier, shell commands run in an ephemeral Docker container with no
network, a read-only root filesystem and only the thread's workspace mounted.
A command that asks for network access is always put to you in `safe` and
`sandboxed`, and what it prints is treated as untrusted.

The gates restrict actions (files, commands, network, spend). The system adds
no restrictions of its own on what the model may say.

## Where things are

Everything a run produces is under `DATA_DIR` (default `./data`):

- `agent.sqlite`: checkpoints, the event log, the thread registry
- `snapshots.git`: workspace snapshots for every thread
- `<user>/workspaces/<thread>/`: the files a thread works on
- `<user>/logs/<thread>/`: full tool outputs that were truncated

## What rewind does not undo

`--rewind` puts a thread's state and workspace files back to a checkpoint and
deletes files created after it. It does **not** undo:

- **Ignored directories**: `.git`, `.venv`, `node_modules`, `__pycache__`
  are never snapshotted, so installed dependencies stay as they are.
- **The workspace's own git history**: your repository's `.git` is never
  read or changed.
- **Anything outside the workspace.**
- **Money already spent**: `--list-threads` and the cost cap count what was
  really spent, including work that was rewound.

## Checking a phase

```powershell
powershell -File scripts/check.ps1 -Phase 2
```
