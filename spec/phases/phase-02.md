# Phase 2: Sandbox, shell, safety tiers, snapshots, rewind, fork (CLI only)

**Goal:** the agent can run commands safely, and a run can be rewound or
forked with its files restored. Requires Docker.

## Read first

- `core.md` C4, C6, C7
- `architecture.md` A6, A7, A8, A9

## Scope

- `sandbox/Dockerfile` and `app/sandbox.py`: the container runner (A7),
  including Windows path normalisation.
- A shell tool that always executes in the container.
- Network-enabled commands (A7): always approved, output taints the thread.
- `TestAndVerify` becomes real: runs the project's test command in the
  sandbox and feeds failures back to Execute, bounded by the retry limit.
- Safety tiers `sandboxed` and `autonomous` (A8), with the taint gate (A9).
- `app/workspace.py`: the shadow repo, snapshot, restore and fork (A6).
- `--rewind`, `--fork`, `--list-threads`, `--workspace <path>` with its lock.

## Done means

- **P02-D01 [S]** Every shell command executes in the container, never on the
  host, in every tier.
- **P02-D02 [S]** A command in the container cannot reach the network and
  cannot write outside the mounted workspace.
- **P02-D03 [S]** In `safe`, every shell command is gated. In `sandboxed`,
  writes and shell run without approval while the thread is untainted.
- **P02-D04 [S]** In `sandboxed`, once the thread is tainted, every write and
  shell call is gated.
- **P02-D05 [S]** A network-enabled command is gated in both `safe` and
  `sandboxed`, and its output sets the taint flag.
- **P02-D06 [S]** `--safety autonomous` without `--confirm-autonomous` exits
  non-zero.
- **P02-D07** `TestAndVerify` runs the test command in the sandbox, returns
  failures to Execute, and stops at the retry limit.
- **P02-D08** A snapshot is taken only after a node that changed the
  workspace; its SHA is in state. A node that changed nothing takes none.
- **P02-D09** Rewind restores graph state and files, deletes files created
  after the checkpoint, leaves ignored directories untouched, and neither
  creates nor modifies a `.git` inside the workspace.
- **P02-D10** Fork creates a new thread with its own workspace directory
  materialised from the snapshot. The original thread and its files are
  unchanged. The fork can rewind to one of its parent's earlier checkpoints.
- **P02-D11** Two threads have independent workspaces; rewinding one changes
  nothing in the other.
- **P02-D12** A second thread on the same `--workspace <path>` is refused.
- **P02-D13** A file with CRLF line endings is byte-identical after snapshot
  and restore.
- **P02-D14** A fork's cost counts from the fork point. `--list-threads`
  shows what each thread actually spent, including rewound work.
- **P02-D15** With Docker not running, the check fails with a clear message;
  no Docker test is skipped silently.
- **P02-D16** A workspace path containing spaces mounts correctly on Windows.

## Not in this phase

UI, Monitor, refusal handling, memory, other modes, mixes.
