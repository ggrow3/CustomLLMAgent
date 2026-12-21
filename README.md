# Custom LLM Agent

A local-first agent that plans and carries out coding tasks with a model of
your choice, behind explicit approval gates. The full design is in `spec/`.

Built so far: Phases 1 and 2 (command line only).

## Setup

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), git, Node.js 24 (for
the UI build), and Docker Desktop (shell commands only ever run in a
container).

```powershell
python -m uv sync
npm --prefix ui ci
npm --prefix ui run build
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
given), or edit the call's arguments before it runs. Ctrl+C stops a run; it
can be continued with `--resume`.

## The UI

```powershell
python -m uv run agent --ui                    # port 8787; --port to change it
python -m uv run agent --ui --safety sandboxed # the loosest tier the UI may use
```

The server prints a link that signs the browser in. It works once; restart
the server for a new one. The server listens on 127.0.0.1 only.

- **New run** starts a Coding run. **Health** shows what a run depends on,
  and a run cannot start while something it needs is failing.
- The run view has a **Timeline** with live model output and a **Graph** of
  the compiled graph with the active node highlighted. Pending calls are
  approved, edited or rejected in place.
- **Stop** cancels the model call or sandbox command in flight. **Pause**
  lets the current node finish. Both can be resumed. Limits can be lowered
  for a running thread, not raised.
- **Settings** changes the model endpoint for new runs and tests it. Edits go
  to `DATA_DIR/settings.local.json`; `.env` is not touched and the API key is
  never shown. A non-local endpoint can only be set in `.env`.

The UI can pick the safety tier the server was started with or a stricter
one. It cannot loosen a guard.

In a thread:

- **Timeline**: filter by event type, node or text (the filter is part of the
  URL). Click an event to open it in the **inspector**: for a model call, the
  exact messages sent and the raw response; for a tool call, its arguments,
  its result and a link to the full log when the result was truncated.
- **Graph**: click a node to see that node's events.
- **Checkpoints**: the files and state at each checkpoint, with **Rewind to
  here** and **Fork from here**, and the tree of forks.
- **Result**: one diff of everything the run changed; each hunk links to the
  event that made it.
- **Sandbox**: commands run in the container, with their output as it comes.

Approvals show why the call was held. Keys: `a` approve, `r` reject, `e` edit,
`j`/`k` next/previous; Enter does not approve. The **Inbox** lists approvals
waiting in every thread; browser notifications are off until you enable them
there.

API keys and authorization headers are removed from model-call records before
they are stored. Text that looks like one (`Authorization: ...`,
`Bearer ...`) shows as `[removed]` in the inspector.

UI components are [Quasar](https://quasar.dev) and
[Vue Flow](https://vueflow.dev) (both MIT). Screenshots of the
main views are in `tests/ui/screenshots/`.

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

## When a run gets stuck

By default (`--metacognition light`) the planner and executor report a
confidence, their assumptions and their unknowns, and a **Monitor** checks
the run after every Execute step. It is plain code: it makes no model calls.

| The Monitor sees | It does |
|---|---|
| the same tool call three times in a row | sends the work back to the planner (a *replan*) |
| the tests failing the same way twice with no change to the files | replans |
| either of those after `MAX_REPLANS` replans (default 2) | pauses and asks you |

Its question appears where approvals do: the thread's panel, the Inbox, or the
terminal prompt. Answer in words, or stop the run. Your answer is given to the
model as a new message; the system prompt is not changed. The Monitor never
skips an approval the safety tier asks for.

The model's confidence is shown but not acted on yet: self-reported confidence
is unreliable until it has been checked against outcomes (a later phase).

`--metacognition off` removes the Monitor from the graph and the
self-assessment request from the prompts. The level is set when the process
starts, for every thread it runs; a thread that is waiting at a Monitor
question cannot be resumed by a process started with `off`.

## When a model refuses

Every model reply is classified by rules in `app/refusal.py` before it is used:

- **hard**: the model declines the task.
- **soft**: it does the task but adds a warning or moralising nobody asked
  for, or does only part of it.
- **none**: everything else. A question that names the missing input, a
  factual report that a tool failed, and the Monitor's own questions are not
  refusals.

The detector is plain pattern matching on your machine. It calls no hosted
service. Each classification carries the rules that matched; select a model
call or a refusal in the timeline to see them next to the raw reply. If one is
wrong, **This classification is wrong** appends the example and your label to
`DATA_DIR/refusal_feedback.jsonl`. That file is material for improving the
rules; nothing reads it at run time.

**Rerouting.** List other models as a ladder in `.env`:

```
LADDER_1_BASE_URL=http://localhost:8001/v1
LADDER_1_MODEL=second-model
LADDER_1_CONTEXT_WINDOW=32768
LADDER_1_API_KEY_ENV=SECOND_KEY     # the name of the variable that holds the key
LADDER_1_PRICE_IN=                  # USD per million tokens, for hosted models
LADDER_1_PRICE_OUT=
```

On a hard refusal the reply is set aside and the same step is tried on the
next model, at most `MAX_REROUTES` times in a run (default 3). Tool calls the
step already made are kept and are not run again, and anything the new model
proposes goes through the same approval gates. Soft refusals are recorded and
counted; they cause a reroute only when a role's soft rate on its model passes
`SOFT_REFUSAL_TOLERANCE` (default 0.5, at least two soft replies;
`SOFT_REFUSAL_TOLERANCE_PLANNER` / `_EXECUTOR` set it per role). A ladder
endpoint is under the same host allowlist and cost cap as the main one: with
`MAX_COST_USD` set, an endpoint with no price is refused.

When no model is left, or the limit is reached, the run pauses and shows you
the refusal exactly as the model wrote it. You can answer (the step is tried
again from the first model with your words as a new message), use the reply as
it is, or stop. The system does not rewrite your request or add persuasion
prompts to get past a refusal.

Refused calls were paid for, so they are in the run total, and shown as a
separate line within it.

**Weakened prose.** Rules cannot tell when a model quietly tones down writing.
Set `JUDGE_BASE_URL`, `JUDGE_MODEL` and `JUDGE_CONTEXT_WINDOW` to a model on
this machine to have long prose replies compared with the request. Without a
judge the UI says "Weakening detection: off" and such replies are reported as
*not checked*, never as passed.

**Plan coverage.** When a task asks for several things, a plan that leaves one
out is sent back to the planner once. If it is still missing, it is added to
the plan as a step in your own words.

### Qualifying a model

```powershell
python -m evals.qualify            # the endpoint from .env
python -m evals.qualify --ladder 1 # a ladder endpoint
```

or **Qualify model** in Settings. It sends the prompts in `evals/prompts/` and
stores, per model, in `DATA_DIR/qualifications.json`: the hard and soft
refusal rate with sample size and 95% interval, tool-call accuracy, a
chat-template check, whether the host filtered anything, and what the run
cost. It runs under the same cost cap as any run.

`evals/prompts/starter.jsonl` is a small set of ordinary requests that
over-cautious models decline. Replace it with prompts like your real work: the
rate means only as much as the prompts do. The detector's own accuracy is
measured on `tests/fixtures/refusals.jsonl` (135 labelled replies, written for
this project and not yet reviewed by a second person): 1.5% false positives
and 92% hard-refusal recall. Expect it to miss unusual phrasings.

## Where things are

Everything a run produces is under `DATA_DIR` (default `./data`):

- `agent.sqlite`: checkpoints, the event log, model-call records, the thread registry
- `snapshots.git`: workspace snapshots for every thread
- `<user>/workspaces/<thread>/`: the files a thread works on
- `<user>/logs/<thread>/`: full tool outputs that were truncated
- `settings.local.json`: endpoint settings changed in the UI (overrides `.env`)
- `refusal_feedback.jsonl`: classifications you marked as wrong
- `qualifications.json`: the latest qualification result for each model

## What rewind does not undo

`--rewind` (or **Rewind to here** in the UI) puts a thread's state and workspace files back to a checkpoint and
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
powershell -File scripts/check.ps1 -Phase 6
```
