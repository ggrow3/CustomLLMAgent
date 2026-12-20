# Architecture

## A1. Layers

- **Outer: LangGraph `StateGraph`**, one per mode. Owns state, checkpointing,
  `Send()` fan-out, `interrupt()` gates, rewind and fork.
- **Inner: PydanticAI `Agent`**, run inside graph nodes. Owns the model call,
  typed outputs, validated tool arguments, and retry with error feedback on
  malformed JSON.

## A2. State and reducers

Graph state is plain, serialisable data. Every field that parallel branches
can write has an explicit reducer.

| Field | Type | Reducer |
|---|---|---|
| `histories` | `dict[str, str]` | merge by key; two writers to one key is an error |
| `tainted_by_untrusted` | `bool` | logical OR (can never return to false) |
| `taint_sources` | `list` of `{kind, ref, at}` | append |
| `step_count`, `tool_retries`, `replans`, `reroutes`, `escalations` | `int` | sum |
| `cost` | structured (see A5) | sum per state |
| `pending_call` | object or null | last write; only the Execute node writes it |
| `snapshot_sha` | `str` | last write; only the snapshot step writes it |

Message history rules:

- PydanticAI message history is stored as a UTF-8 JSON string produced by
  `ModelMessagesTypeAdapter.dump_json()` and read back with `validate_json()`.
- Never store raw `ModelMessage` objects in state, and never use LangGraph's
  `add_messages` reducer.
- `histories` is keyed by agent: `planner`, `executor`, `writer`, and
  `research:<branch_id>` for each fan-out branch, so parallel branches never
  write the same key.
- State carries `history_schema`, set to the pinned `pydantic-ai` version. On
  load, a mismatch raises a clear error naming both versions. It is never
  ignored.

## A3. Approval design

- Write, shell and memory-write tools are declared approval-required
  (deferred). When the agent requests one, it returns the pending call instead
  of executing it.
- The Execute node stores the pending call and the message history in state.
- A **separate** `ApprovalGate` node calls `interrupt()`. Never call
  `interrupt()` from inside a tool.
- On resume, the stored call is executed exactly as stored (or as edited by
  the user), with no model call before it executes. The result is then fed
  back to the agent with the stored history.
- Whether a call needs approval is decided in code by `safety.py` from the
  safety tier, the tool kind and the taint flag. The model has no say.
- The decision returns a reason (`tier`, `taint`, `network` or `memory`),
  which is carried on the approval-request event so the CLI and UI can show
  why the call was gated.

## A4. Event stream

Every node transition, tool call, approval request, monitor decision, refusal
classification, snapshot, and model call (with model, host, tokens in and
out, and cost) is emitted as a typed event with a monotonically increasing ID
per thread. Events are persisted. The CLI, the UI and the API all consume
this one stream and call one resume path.

- **Model output deltas (from Phase 3).** While a model call is in flight,
  its text is emitted as transient delta events. Deltas are not persisted
  individually; the final text is, and equals the concatenated deltas.
- **Call payloads (from Phase 4).** For each model call, the exact request
  messages and the raw response are stored and linked from the call's event.
  API keys and auth headers are removed before storage.

## A5. Cost accounting and the cost cap

- Each model call's cost is computed from reported token usage and the
  model's configured prices, stored in state and in the event.
- Cost has three states that are never conflated:
  - a dollar amount (prices configured),
  - `local` (localhost endpoint, no charge),
  - `unknown` (remote endpoint with no prices configured).
- `unknown` is never displayed or summed as $0. A total that includes any
  `unknown` call is reported as "at least $X".
- `MAX_COST_USD` is enforced from Phase 1: the run stops before a call that
  would exceed it, and a call whose cost is `unknown` is refused while a cap
  is set.
- Everything counts: refused-and-rerouted calls, replans, critic calls,
  compaction calls, qualification runs. Rewinding does not reduce what a
  thread has already spent.

## A6. Workspaces, snapshots, rewind, fork

**Workspaces**

- Each thread has its own workspace at
  `DATA_DIR/<user_id>/workspaces/<thread_id>/`. File tools are confined to
  it: absolute paths, `..` traversal and symlinks that leave it are rejected.
- `--workspace <path>` binds a thread to an existing directory instead. The
  binding takes an exclusive lock: a second thread on the same path is
  refused. A fork of such a thread always gets a new directory under
  `DATA_DIR`.

**Snapshots**

- One bare shadow repository at `DATA_DIR/snapshots.git` holds every thread's
  snapshots, with one ref per thread: `refs/threads/<thread_id>`.
- Snapshots are taken with `GIT_DIR` pointing at the shadow repo and
  `GIT_WORK_TREE` pointing at the thread's workspace. The workspace's own
  `.git`, if any, is never read, created or modified.
- A snapshot is taken only after a node that wrote files or ran a shell
  command, not at every checkpoint. The commit SHA is recorded in state.
- The shadow repo sets `core.autocrlf=false` and `core.longpaths=true`, so
  files round-trip byte for byte on Windows.
- A configurable ignore list defaults to `.git`, `.venv`, `node_modules`,
  `__pycache__`.

**Rewind and fork**

- Rewind restores graph state and the workspace: files are checked out from
  the snapshot, and files created after it are deleted. Ignored paths are
  left untouched.
- Fork creates a new thread with a new ref at the same commit and a new
  workspace directory materialised from it. The original thread is unchanged.
  Because all threads share one shadow repo, a fork can rewind to its
  parent's earlier snapshots.
- Not rewound, and stated in the README: ignored directories (installed
  dependencies), the workspace's own git history, anything outside the
  workspace, and money already spent.

## A7. Sandbox and shell

- Shell commands always run inside a Docker container, in every safety tier.
  They never run on the host. Tiers differ only in whether approval is needed.
- The container is ephemeral, has no network, runs `bash`, and mounts only the
  thread's workspace. Windows paths (including paths with spaces) are
  normalised for Docker Desktop.
- The image is `SANDBOX_IMAGE`, built from the user-editable
  `sandbox/Dockerfile`. Project dependencies are installed either by editing
  that Dockerfile or by a **network-enabled command**.
- A network-enabled command runs in the same image with network access. It
  always requires approval in `safe` and `sandboxed`, and its output is
  untrusted, so it sets the taint flag.
- File tools run in the app process, confined as in A6.

## A8. Safety tiers

| Tier | File writes | Shell | Notes |
|---|---|---|---|
| `safe` (default) | approval every time | approval every time | Research is read-only; Writing writes only under its drafts directory |
| `sandboxed` | no approval | no approval | until the thread is tainted, then approval every time |
| `autonomous` | no approval | no approval | requires `--confirm-autonomous`; disabled in remote mode |

Memory writes follow the same rule as file writes.

## A9. Taint

- `tainted_by_untrusted` is a boolean in graph state with an OR reducer. It
  starts false and can never return to false within a thread, including
  across compaction. A fork inherits the value at the fork point.
- It is set whenever untrusted content (C4) enters the thread. The content is
  also wrapped in `<untrusted_source>` tags when placed in a prompt.
- Each time it is set, an entry is appended to `taint_sources` with the kind
  (`web`, `mcp`, `brief`, `memory`, `network_command`), a reference (URL,
  server name, thread ID, memory ID or command) and the time.
- In `safe` and `sandboxed`, every write, shell and memory-write call in a
  tainted thread is gated for approval, deterministically, in code.
- A memory saved by a tainted thread is stored with `tainted: true`.
  Recalling it sets the recalling thread's flag.
- Rewinding to a checkpoint before the taint restores the earlier value,
  because the untrusted content is no longer in that state.

## A10. Network and key guards

- **Host allowlist.** Every outbound model and embedding request passes
  through one HTTP transport that raises before any network call if the host
  is not allowed. In Phases 1–8 the allowed hosts are the configured endpoint
  and ladder hosts. From Phase 9 each mix declares its own allowlist.
- **Free mixes** never load paid API keys.
- **`LOCAL_ONLY=true`** blocks every model and embedding call to a
  non-localhost host and refuses `hybrid_failover`. Web search and scraping
  still reach the internet unless `--no-web`; the README says so.
- **`--require-zdr`** refuses any endpoint not marked `zdr: true`.

## A11. Context management

- **Tool-output truncation (Phase 1).** A tool output above a configured size
  is truncated before it enters state. The full output is written to
  `DATA_DIR/<user_id>/logs/<thread_id>/`, and the truncated text carries a
  pointer the agent can pass to a `read_log` tool.
- **Context guard (Phase 1).** Before each model call the request size is
  estimated. If it would exceed the model's `context_window`, the run pauses
  with status `context_full` instead of sending the request.
- **Summarisation (Phase 12).** Older turns are summarised once usage crosses
  70% of the active model's `context_window`. Index 0 is never touched, and
  the taint flag is never cleared.

## A12. Message layout

- Index 0 holds the static system prompt and tool schemas, byte-identical
  across runs for a given model profile, so prompt caching and vLLM prefix
  caching hit.
- Recalled memories, lessons and timestamps go in a separate context message
  after it.

## A13. Artifacts contract

`DATA_DIR/<user_id>/artifacts/<thread_id>/` holds:

- `report.md` (Research), including a list of every source fetched.
- `brief.json`: claims, each with source URL, verified flag and confidence.
- `run.json`: mode, models used, total tokens, cost, taint flag, status.

`--from-thread <id>` reads another thread's artifacts. They are untrusted.

## A14. Run control

Built in Phase 3. The CLI (Ctrl+C) and the UI use the same code path.

- **Stop:** cancels the in-flight model call or kills the in-flight sandbox
  command, checkpoints, and ends the run with status `stopped`. File writes
  are atomic (write to a temporary file, then rename), so a stop never leaves
  a partial file. A stopped run can be resumed.
- **Pause:** the current node finishes, then the run parks. Resume continues
  from there.
- **Tighten limits:** `MAX_STEPS`, `MAX_TOOL_RETRIES`, `MAX_COST_USD` and the
  other limits can be lowered for a running thread. The server rejects any
  request to raise one; raising needs CLI flags or `.env` and a new run.
