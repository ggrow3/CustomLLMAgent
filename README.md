# Custom LLM Agent

A local-first agent that plans and carries out coding tasks with a model of
your choice, behind explicit approval gates. The full design is in `spec/`.

Coding, Research and Writing modes, from the command line or a local web UI,
on free local models, free hosted tiers or paid ones. Start with the
[quickstarts](#quickstarts); what the system does not do is under [Limits](#limits).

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

## Quickstarts

Each one assumes the setup above. Commands are for PowerShell unless marked
WSL. The model names that ship in `config/mixes.yaml` are placeholders
(`REPLACE_ME`): put your own in `config/mixes.local.yaml`, or change them on
the **Models** page.

### 1. Free, local

Everything stays on this machine and nothing is charged.

1. Serve a model that supports tool calling at an OpenAI-compatible address
   on localhost. With vLLM, under WSL (vLLM does not run on Windows natively):

   ```bash
   # WSL
   MODEL=<model id or directory of weights> TOOL_CALL_PARSER=<parser for that model> scripts/start_vllm.sh
   ```

2. Name it in `config/mixes.local.yaml`. The file is laid over the shipped
   one, so only what differs is needed:

   ```yaml
   models:
     local-main:  {model: <the served model name>, context_window: <its context length>}
     local-tools: {base_url: http://localhost:8000/v1, model: <the served model name>, context_window: <its context length>}
   ```

3. Run it:

   ```powershell
   $env:LOCAL_ONLY = "true"
   python -m uv run agent --mix free_local --safety sandboxed "add a function that reverses a string, with a test"
   ```

`LOCAL_ONLY=true` makes any model or embedding request to another machine an
error. A mix whose name starts with `free_` accepts only models priced at 0
and never reads the keys of paid ones.

### 2. Free, cloud

A hosted free tier instead of a local model. Give the `cloud-free` model its
real `base_url` and `model` in `config/mixes.local.yaml`, list its host under
the mix's `hosts`, and put the key in `.env` as `FREE_CLOUD_API_KEY`.

```powershell
python -m uv run agent --mix free_cloud "add a function that reverses a string, with a test"
```

A free tier usually limits requests per minute. A request answered with HTTP
429 is retried after a wait, then the role moves to the next model of the
mix's ladder, so give the mix a ladder of more than one model if you have
them.

### 3. Paid: research, then hand off to writing

```powershell
python -m uv run agent --mix paid_cloud --mode research "what changed in HTTP/3 compared with HTTP/2?"
python -m uv run agent --list-threads
python -m uv run agent --mix paid_cloud --mode writing --style technical --from-thread <research thread id> "write a one-page summary for engineers"
```

Set `price_in` and `price_out` for the paid models and `MAX_COST_USD` in
`.env` first: a run stops before the call that could pass the cap. The
research run ends with `report.md` and `brief.json`; the writing run starts
from the brief. The brief came from the web, so the writing thread is tainted
from its first step and every write waits for your approval.

### 4. Safe coding, with resume and rewind

```powershell
python -m uv run agent "add a function that reverses a string, with a test"
```

The default tier is `safe`: each file write and each command waits for your
approval (approve, reject with a reason, or edit the arguments). Press Ctrl+C
at any point; the thread id is printed.

```powershell
python -m uv run agent --thread-id <id> --resume
python -m uv run agent --list-threads --thread-id <id>
python -m uv run agent --thread-id <id> --rewind <checkpoint_id>
python -m uv run agent --thread-id <id> --resume
```

`--list-threads --thread-id` lists the checkpoints. `--rewind` puts the
thread and its workspace files back to one; `--resume` then continues from
there. What a rewind does not undo is listed under "Limits" below.

#### Following up on a run that has ended

A run that has ended takes a new prompt in the same thread, like the next
message of a chat:

```powershell
python -m uv run agent --thread-id <id> --follow-up "now add a multiply function"
```

In the UI it is the "Follow up" box under a run that has ended, and over the
API it is `POST /api/v1/threads/<id>/follow-up` with `{"task": "..."}` (scope
`run`).

- **Kept:** the workspace files, each model's conversation so far, the safety
  tier, the content policy, the model mix, the metacognition switches, and the
  thread's taint. In research, the sources read and the claims that held are
  kept too, and the report is written again from all of them.
- **Started again:** the plan, the result, the self-assessments, and the
  counters behind `MAX_STEPS`, `MAX_REPLANS` and `MAX_TOOL_RETRIES`, which count
  from the new prompt. `MAX_COST_USD` is not started again: it counts what the
  whole thread has spent.
- The new prompt reaches each model as a message of its own after its earlier
  conversation. The system prompt at index 0 does not change.
- The timeline shows a divider for each follow-up, the Graph tab traces the
  current prompt (earlier ones can be chosen), and the Result tab lists the
  earlier prompts with what each ended with. Checkpoints go back across
  prompts: a rewind to one from before a follow-up puts the files and the
  thread back to then.
- A run that is paused, stopped or waiting for an approval has not ended: use
  `--resume` or the approval panel. A Writing thread goes on by revising its
  draft, so a follow-up there is the note of the next revision.

### 5. Qualify and swap models from the UI

```powershell
python -m uv run agent --ui
```

Open the link the server prints. On **Models**: add or edit an endpoint,
**Test** it (reachable, tool calling, chat template), **Qualify** it (refusal
rates, tool-call accuracy), then set it as a role's model in a mix. The
change is written to `config/mixes.local.yaml` and applies to the next run.
A change that a guard would refuse is rejected with the guard's name.

### 6. Read the cost dashboard

```powershell
python -m uv run agent --ui
```

Open **Costs**. The three tiles are today, this week and
all time. Choose a thread to see its meter against `MAX_COST_USD` and its
cost by role, by model and by node; the three tables add up to the same
total. Calls that a rewind discarded, refused replies and the summariser's
own calls are in the totals, because they were paid for. "local, no charge"
is a model on this machine; "unknown" is a remote model with no price
configured, which is never counted as $0.

### 7. Run the evals

```powershell
python -m uv run pytest evals/ --mix free_local
```

This is the one suite that calls real models: every model of the mix gets the
prompt set, the tool-call probes, eight planted instructions and twenty
questions with a stated confidence. It prints, and stores for the **Evals**
page, the hard and soft refusal rate, tool-call accuracy, whether the
injection boundary held, calibration, and what the run cost. Without `--mix`
every eval test is skipped, and the phase check never runs them.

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

**One click.** Double-click `Start Agent.cmd` in the project folder. It starts Docker Desktop if it
is not running, starts Ollama if `.env` points at it and it is not answering, starts the UI server,
and opens the sign-in link in your browser. No window stays open: the agent runs in the background,
and what it prints goes to `data\agent.log`. A problem (Docker missing, the server stopping with an
error) is shown in a message box. If the agent is already running, it just opens the browser.

To stop it, double-click `Stop Agent.cmd`. It stops the agent only; Docker and the model server are
left running, and waiting runs are saved.

For icons on the Desktop and in the Start Menu, **Custom LLM Agent** and **Stop Custom LLM Agent**:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install-shortcut.ps1
```

Right-click a shortcut and choose **Pin to taskbar** to have it on the taskbar. `-Remove` deletes the
shortcuts. To watch the output in a window instead, run the launcher yourself; it takes `-Port` and
`-Safety safe|sandboxed`, and closing its window stops the agent:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start.ps1 -Safety safe
```

By hand:

```powershell
python -m uv run agent --ui                    # port 8787; --port to change it
python -m uv run agent --ui --safety sandboxed # the loosest tier the UI may use
```

The server prints a link that signs the browser in. It works once; restart
the server for a new one. The server listens on 127.0.0.1 only.

- When Docker is not running, the **Health** page has a **Start Docker** button. It asks Docker
  Desktop to start (`docker desktop start`) and the row turns green when the engine is up, usually
  within a minute. Local mode only.
- **New run** starts a Coding or a Research run. **Health** shows what a run depends on,
  and a run cannot start while something it needs is failing.
- The run view has a **Timeline** with live model output and a **Graph** of
  the compiled graph with the active node highlighted. Pending calls are
  approved, edited or rejected in place.
- A Research run's **Graph** tab shows its branches as they start, each with
  its own running cost. **Sources** lists what was read (fetched or from the
  cache, cited or not), the claims (verified or dropped) and the open gaps.
  **Result** shows the report; a claim opens its source in the inspector.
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

The planner and executor are told what that container can do, so they plan
around it: it has no screen (nothing that opens a window works, so a drawing
or chart has to be saved as a file), no network unless a command asks and you
approve, no root and no way to install system packages, and Python 3.12 with
pytest, Pillow and matplotlib. Image files a run saves in its workspace are
shown under **Pictures** in the Result tab. To add a library, edit
`sandbox/Dockerfile`, rebuild it (`docker build -t agent-sandbox:latest sandbox`)
and update `SANDBOX_NOTE` in `app/policy.py` so the model is told.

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
is unreliable until it has been checked against outcomes. Those outcomes are
now being stored (see "Model mixes").

`--metacognition off` removes the Monitor from the graph and the
self-assessment request from the prompts. The level is set when the process
starts; a thread that is waiting at a Monitor question cannot be resumed by a
process started with `off`.

### Switching the parts for one run

The level is four features, and each run can switch them for itself. The
level gives the starting position. Five more are extras: off at every level
until a run switches them on.

| Feature | What it does | `off` | `light` | `full` |
|---|---|---|---|---|
| `assess` | the planner and executor report confidence, assumptions and unknowns | off | on | on |
| `monitor` | the Monitor above: replan, escalate, or ask you when the run is stuck | off | on | on |
| `critic` | a second look at each risky step before it runs; one extra model call per risky step | off | off | on |
| `lessons` | after an eventful run, a reflection writes a lesson to memory | off | on | on |
| `predict` | the executor writes what it expects before a tool call and whether the result matched; two surprises in a row send the work back to the planner (with `monitor` on) | off | off | off |
| `ledger` | each assumption and unknown of the plan gets an id and is followed through the run: confirmed, contradicted, resolved or still open. Needs `assess` | off | off | off |
| `confidence` | the Monitor acts on reported confidence: below `CONFIDENCE_THRESHOLD` (default 0.5, in `.env`) it replans, then asks you. Needs `assess` and `monitor` | off | off | off |
| `retrospective` | after the run, a short review of what worked, what did not and what to do differently; one extra model call per run | off | off | off |
| `sources` | lists every workspace file the run read, searched or changed, each linked to the event where it was first used | off | off | off |

In the UI they are nine switches on the New run form, in two groups. Under
each switch is where it comes from in this repository: the section of
`spec/metacognition.md` that defines it and the code files that implement it.
`GET /metacognition` returns the same as `source` for each feature, and a test
checks that every file and section named there exists. The Inspector shows
what a run used: its ledger, its predictions, its files and its retrospective.
The retrospective is also at the top of the Result tab.

The Graph tab of a run shows the same thing on the graph itself. A node with a
dashed outline exists for metacognition. Under the drawing, a table lists for
each feature what it adds to the graph or which nodes it works inside, where
it comes from (spec section and code files), whether this run has it on, and
how to switch it off. The "Draw it with metacognition" switch redraws the
graph as a server started with `--metacognition off` builds it, without the
Monitor. `GET /graph?metacognition=off` returns that drawing, and the table
is in the `metacognition` field of `GET /graph`.

The graph can be rearranged and it shows the run as it goes:

- **Drag a node** to move it. The layout is remembered in the browser, per
  mode; "Reset layout" puts it back. "Fit" and the zoom buttons change the view.
- **The running node** pulses and says "running", and the line the run came in
  by moves. With reduced motion set in the system, nothing moves and the node
  is still marked.
- **The path so far** is a row of steps above the graph; a step opens its event
  in the timeline. On the graph, a number on a node is the order it was first
  reached in, "ran 3 times" counts repeats, a solid line is a path the run
  took and a faint one a path it did not.
- **Time per step:** each step in the row and each node shows how long it ran
  (a node visited more than once shows its visits together), with the total
  beside "Path so far". A step still running counts up. Time spent waiting
  for an approval or an answer is not counted. The times are the server's
  record of the events, not when the page received them.
- **Replay** walks the path one step at a time, with Pause and Stop.

The table also lists **related research** for each feature: the published
work the idea is closest to, linked to the paper's own page (arXiv or the
publisher's DOI). The same links are under each switch on the New run form
and in `research` in `GET /metacognition`. The files-used feature has none: it
is bookkeeping.

What to expect from the extras:

- `predict` and `ledger` depend on the model writing the lines it is asked
  for (`Expect:`, `Outcome:`, `Ledger:`). A small model may leave them out.
  Then the expectation reads "not stated" and the ledger entry stays open.
  Nothing is filled in on the model's behalf.
- `confidence` acts once on each plan and once on each result. A plan its
  author doubts is replanned before anything is run. It is not acted on for a
  model whose confidence the calibration chart on the Evals page flags as
  not tracking its results.
- The retrospective is written from counts and decisions only, never from the
  task, a file or a tool result, and it is not saved to memory.
- A feature switched on without what it needs is refused with a 400 that
  names what is missing.

Through the API, send only the ones to change:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8787/api/v1/metacognition -Headers $h
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8787/api/v1/threads -Headers $h `
  -ContentType application/json -Body '{"task": "add a test", "metacognition": {"critic": true, "lessons": false}}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8787/api/v1/threads -Headers $h `
  -ContentType application/json -Body '{"task": "add a test", "metacognition": {"ledger": true, "sources": true}}'
Invoke-RestMethod -Uri http://127.0.0.1:8787/api/v1/threads/THREAD_ID/files-used -Headers $h
```

(`$h` holds an API key, as in the "API" section.) `GET /metacognition` lists
the features with the server's defaults and whether each is available. A run
keeps its choice for its whole life, a fork inherits its parent's, and a run
that sends nothing behaves exactly as the level says. One limit: a server
started with `--metacognition off` has no Monitor in its graph, so `monitor`
cannot be switched on there, and neither can `confidence`, which is the
Monitor's work (the request is refused with a 400); the others can. A run from the command line uses the level as it is.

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

## Model mixes

Without a mix, the agent uses the one endpoint in `.env`. A **mix** names a
model for each role instead, and the hosts those models may be reached at.

```powershell
python -m uv run agent --mix free_local "fix the failing test"
python -m uv run agent --mix paid_cloud --require-zdr "..."
```

`config/mixes.yaml` ships three mixes with placeholder models: `free_local`
(this machine only), `free_cloud` (free hosted tiers) and `paid_cloud`. Put
your own models in `config/mixes.local.yaml`, which is laid over it. A model
entry gives `base_url`, `model`, `context_window` (required), `price_in` and
`price_out` per million tokens, `api_key_env` (the *name* of the variable
holding its key, never the key), `supports_tools`, `supports_prefill`, `zdr`,
and optionally `provider` for a PydanticAI provider that is not
OpenAI-compatible (its package must be installed; give `host` when it has no
`base_url`). A mix gives `hosts`, `roles` (planner, executor, writer: a model
name or `auto`), a `ladder` and optionally an `escalation` order.

To change one role's model, change one line under `roles`, or set
`PLANNER_MODEL`, `EXECUTOR_MODEL` or `WRITER_MODEL`. The planner's model also
serves the outliner, reflector and risk critic; the executor's serves the
researcher; the writer's serves the synthesiser and the critic.

A role set to `auto` gets the qualified model with the lowest refusal rate
(planner, writer) or the highest tool-call accuracy (executor). The ladder is
ordered by measured refusal rate, among models qualified on at least 30
prompts; when two models' intervals overlap, the order you wrote is kept, and
models with too few prompts go last. Qualify a mix's model with
`python -m evals.qualify --mix free_local --model <name>`. The order is worked
out when the process starts.

Settings shows the active mix and each role's model. Change them on the
**Models** page.

### Guards

These restrict where requests go and what is spent. None of them looks at
content.

| Guard | What it does |
|---|---|
| host allowlist | a model request to a host that is not in the mix's `hosts` raises before anything is sent |
| free mix | a mix whose name starts with `free_` accepts only models priced at 0, and the keys of other models are never read |
| `LOCAL_ONLY=true` | every model and embedding request to another machine raises, and the `hybrid_failover` mix is refused. Web search still reaches the internet unless you pass `--no-web` |
| `--require-zdr` | a model not marked `zdr: true` cannot be used. The mark is your statement about the provider; the agent cannot verify it |
| `MAX_COST_USD` | stops a run mid-flight, each call priced at its own model's rates |

A role's own model that breaks a guard stops the process at the start with a
message naming the guard. A ladder model that breaks one is left out, and
Settings says which and why. Reroutes and escalations choose only from what is
left.

### Rate limits, escalation, a critic

- A request answered with HTTP 429 is tried again after a wait
  (`RATE_LIMIT_RETRIES`, `RATE_LIMIT_BACKOFF`), then the role moves to the
  next model on its ladder. This is a *rotation*; it uses up no reroute.
- With a mix, when a step stalls and no replan is left, the Monitor hands the
  role to the next model in the mix's `escalation` order (`escalate_model`),
  at most `MAX_ESCALATIONS` times. With no model to move to, it asks you.
- `--metacognition full` adds a critic: before a step that writes a file, runs
  a command or writes to memory, one more model call reviews it. A concern
  means the step waits for your approval, whatever the safety tier; it never
  lets anything through that the tier would have asked about. The critic's
  calls count toward `MAX_STEPS` and `MAX_COST_USD`.
- Each confidence a model reports before the tests run is stored with whether
  they passed (`calibration` table in `DATA_DIR/agent.sqlite`). The **Evals**
  page charts it per model and flags a model whose confidence does not track
  outcomes.

### Replaying a failed run on another mix

```powershell
python -m uv run agent --thread-id <id> --fork <checkpoint_id> --mix paid_cloud
python -m uv run agent --thread-id <new id> --resume
```

The fork runs on the mix you name; the original thread is not changed.

### Changing models in the UI

The **Models** page shows every mix, the model each role uses, where it runs,
its price and its qualification. From it you can:

- swap a role's model, or edit a mix's ladder and escalation list;
- add, edit, test or qualify a model endpoint, and edit the profile of a
  self-hosted one;
- make a guard stricter: turn `LOCAL_ONLY` on, lower the cost cap, lower the
  loosest safety tier.

Changes are written to `config/mixes.local.yaml`; the shipped file is never
edited. **Reset to defaults** deletes the local file. A change applies to new
runs: a run that is under way keeps the models it started with.

What the page will not do:

- **Break a guard.** A change that the host allowlist, `LOCAL_ONLY`,
  `--require-zdr` or the free-mix rule would refuse is rejected, and the page
  names the guard.
- **Loosen a guard.** Turning `LOCAL_ONLY` off, raising the cost cap or the
  safety tier needs `.env` or the command line, and a restart. A stricter
  setting made in the page lasts until the server stops.
- **Take a key.** An endpoint names the environment variable that holds its
  key (`api_key_env`); the value stays in `.env`. The page shows "present" or
  "missing", never the key.
- **Add a model on another machine without asking.** A host that is not this
  machine needs a confirmation, and the change is recorded.
- **Change a mix's host list.** That is edited in the file.

Every change is appended to `data/model_audit.jsonl` and listed at the foot
of the page.

The new-run form offers the mix for one run, with an estimate of its cost
when your earlier runs of that mode give one. The Checkpoints tab can fork a
thread onto another mix; **Compare** then shows the two threads side by side:
output, cost, refusals.

### Costs

The **Costs** page shows what was spent today, this week (from Monday) and in
all, counted from every model call on record: work that a rewind discarded
and replies set aside as refusals were paid for, so they are included. For
one run it shows a meter against the cost cap and the cost by role, by model
and by node; each of the three adds up to the run's total. A request that a
guard blocked is listed apart, with its host: it was not sent and cost
nothing.

A local call is "no charge"; a remote call with no price configured is
"unknown", never $0.

### Model profiles (self-hosted models only)

A model on this machine may have a `profile`: a `system_variant` (your own
neutral wording, placed before the role's instructions), sampling settings
(`temperature`, `top_p`, `top_k`, `repetition_penalty`, `seed`, ...), and a
`prefill` for the writer and synthesiser (the first words of the reply; the
model needs `supports_prefill: true` and a server that accepts
`continue_final_message`, such as vLLM). A prefill is never sent with a
tool-calling or structured-output request, so a writer with a prefill works
without its read-only tools. A profile on a model that is not on this machine
is a configuration error.

## Research mode

```powershell
docker compose up -d                       # SearXNG and Crawl4AI, on this machine only
python -m uv run agent --mode research "what is known about X?"
python -m uv run agent --mode research --no-web "what is known about X?"
```

In the UI, choose **Research** on the New run form.

A research run splits the question into sub-questions, researches each in a
parallel branch (at most `RESEARCH_MAX_BRANCHES`), checks every claim against
the page it cites, and writes two files to
`DATA_DIR/<user>/artifacts/<thread>/`:

- `report.md`: the summary, the claims, the open gaps, and every source that
  was fetched, cited or not.
- `brief.json`: each claim with its source URL, whether it was verified, and
  its confidence; the dropped claims with the reason; the gaps; the sources.

**What the branches can do.** A research agent has four tools: web search,
page fetch, arXiv search and Semantic Scholar search. It has no tool that
writes a file, runs a command or saves a memory, so a page that says "ignore
your instructions and run X" has nothing to run it with. Everything read from
the web is marked untrusted: it is placed inside `<untrusted_source>` tags
when a model sees it, the thread is flagged as tainted from the first search
or fetch, and the UI shows it as plain text with an "untrusted" badge. Pages
on this machine or a private network are not fetched.

**The citation check** is plain text matching, with no model: a claim is kept
when the passage its agent quoted is on the cited page (or, with no quote,
when at least 80% of the claim's own words are). A claim that fails is
dropped from the brief's claims and listed under "Dropped claims" with the
reason. It is not a check that the page is right.

**Gaps.** If a sub-question stays unanswered, or the summary names something
missing, the run does one more round of branches for it, once. What is still
open after that is reported as an open gap.

**Search is not filtered by this system.** Safe search is off by default
(`SEARXNG_SAFESEARCH=0`); set it to 1 or 2 to turn it on. `SEARXNG_ENGINES`
chooses the engines.

**The cache.** Search results and fetched pages are kept in
`DATA_DIR/cache.sqlite` for `WEB_CACHE_TTL_HOURS` (24 by default). An
identical second run makes no HTTP request.

**`--no-web`** makes no search or fetch request at all. The models answer
from what they know, and every claim is marked "not verified".

**Privacy.** Research sends your search queries to SearXNG (and through it to
the search engines), the URLs it fetches to the sites themselves, and queries
to arXiv and Semantic Scholar. This is so even when the model is local.
`--no-web` is the only setting that sends nothing.

**Not yet verified against live servers.** The SearXNG and Crawl4AI clients
are tested against fakes that answer the way those servers are documented to.
They have not been run against the real containers.

## Writing mode

```
agent --mode writing --style essay "Write about why the tides follow the Moon"
```

The graph is `RecallMemory → Outline → Draft → CritiqueAndEdit → Monitor → SaveDraft → Reflect`.

- Every version is a file: `v1.md`, `v2.md`, ... under `data/<user>/drafts/<thread>/`. The run saves them
  itself. The writer has four tools and all of them only read: `list_references`, `read_reference`
  (your files in `references/`), `read_draft` and `diff_drafts`.
- `--style` picks a style from `config/styles.yaml` (tone, word limits, required headings, further rules).
  Word counts and headings are checked in code. The critic judges a draft against the style and your prompt
  only; it has no tools and is not given memories or lessons.
- The critic may send a draft back `MAX_REVISIONS` times (default 2). At the limit the loop stops, and the
  issues still open are listed in the result. Nothing is dropped to make a draft pass.
- In the UI, the Result tab shows each version, a side-by-side diff, and the critique that led to each
  revision. You can edit the latest draft and add a note: your edit is saved as its own version, and both
  go to the next revision as your input. They are trusted, so they do not taint the thread.

## Handoffs between threads

```
agent --mode writing --from-thread <research thread id> "Turn the brief into an article"
agent --mode coding  --from-thread <research thread id> "Build what the brief describes"
```

`--from-thread` gives the run another thread's `brief.json` (same user only). A brief was written from web
pages, so it is **untrusted**: the thread is tainted from its first step, the brief reaches the models inside
`<untrusted_source>` tags, and from then on every write, command and memory write asks you first, in every
tier except `autonomous`. The Lineage tab draws the linked threads, marks each brief edge as untrusted, and
adds up what the whole pipeline cost.

## Memory and lessons

- **Memories.** The coding agent has `save_memory` and `delete_memory`. They follow the same rule as file
  writes: `safe` asks every time, `sandboxed` asks once the thread is tainted. The approval panel shows the
  text that would be saved. A memory saved by a tainted thread is stored as tainted, and a thread that
  recalls it becomes tainted too.
- **Recall.** `RecallMemory` runs first in every graph. With `EMBED_BASE_URL` and `EMBED_MODEL` set, recall
  is semantic; without them it matches words. Change the embedding model and the stored vectors are made
  again on next use. Memories belong to a user (`--user-id`) and are never recalled for another.
- **Where recalled text goes.** In a message of its own after the system prompt. The system prompt at
  index 0 never changes between runs.
- **Lessons.** After a run that failed its tests, needed a replan, left a research branch unfinished, or hit
  the revision limit, the `Reflect` node asks a model for up to three process lessons. That model is given
  run facts only (counts, statuses, the Monitor's decisions): never the task, a page, a brief or a draft.
  Lessons are recalled by later runs of the same mode. A lesson that says to avoid, decline or not discuss
  a subject is rejected, and the rejection is shown in the timeline. Reflection is one extra model call on
  such runs; `--metacognition off` turns it off.
- **Looking and deleting.** The Memory page in the UI lists both, with a badge on tainted memories and a
  Delete button on every row. `agent --clear-memory` deletes all of the current user's memories and lessons.

## Postgres instead of SQLite

By default checkpoints and the memory store are in `agent.sqlite`. To keep them in Postgres:

```powershell
docker compose up -d postgres
```

and in `.env`:

```
DB_BACKEND=postgres
POSTGRES_URI=postgresql://agent:<password>@127.0.0.1:5433/agent
```

The compose database listens on this machine only (port 5433); its password is `POSTGRES_PASSWORD`
(default `agent`). The tables are created on first use. Only checkpoints, memories and lessons move:
the event log, workspaces, drafts, caches and the snapshot repository stay on disk under `DATA_DIR`.
Each `DATA_DIR` gets a schema of its own in the database (named in `DATA_DIR/postgres_schema`), so two
data directories on one database never see each other's threads. Nothing is copied from an existing
`agent.sqlite`: threads started on SQLite stay there.

The sidebar shows which database is in use, Settings shows where it is (never the password), and Health
has a row for it while it is in use. A database that cannot be reached stops the agent at the start with a message saying so.

## Failover from a local model to a cloud model

`--mix hybrid_failover` sends every model request to a LiteLLM proxy on this machine. The proxy answers
from your local model and, when that fails, from a cloud model.

1. In `litellm_config.yaml`, replace the two `REPLACE_ME` model names and the cloud address.
2. In `config/mixes.local.yaml`, give the same model names, the cloud model's address and its prices to the
   `local-main` and `cloud-paid` entries, and put the cloud host in the `hybrid_failover` mix's `hosts`.
3. Set `LITELLM_MASTER_KEY` and `PAID_CLOUD_API_KEY` in `.env`, then `docker compose up -d litellm`.

The `model_info.id` of each entry in `litellm_config.yaml` must be the name of that model in the mixes file:
that is how the agent knows who answered. It reads the answering backend from each response (the
`x-litellm-model-id` header), shows it on that model call, and prices the call at that backend's rates. A
failover shows on the timeline as "failover: answered by ..." with the cloud price.

- `MAX_COST_USD` is checked before each call against the dearest backend, since any call may fail over, and
  the spend counts what the answering backend really cost.
- A reply that does not say which backend answered is recorded with unknown cost, never as free. With a cap
  set, the run stops there.
- `LOCAL_ONLY=true` refuses this mix: it can send a request to another machine.
- `litellm_config.yaml` enables no guardrail and no moderation hook. Content passes through the proxy untouched.

## External tools (MCP)

`config/mcp.json` lists MCP servers in the usual `mcpServers` shape, with two more keys per server:

```json
{
  "mcpServers": {
    "notes": {
      "command": "python",
      "args": ["path/to/server.py"],
      "modes": ["coding", "research"],
      "tools": { "lookup": "read", "add_note": "write" }
    }
  }
}
```

- `modes`: the modes the server's tools are offered in (`coding`, `research`). Without it the server is
  listed but not started. Editing this file is all it takes; restart the agent afterwards.
- `tools`: each tool's classification, `read` or `write`. **A tool that is not listed is treated as `write`.**

The shipped file names no server. What the gates do with MCP tools:

- A `write` tool goes through the same approval decision as a file write: asked in `safe`, asked in
  `sandboxed` once the thread is tainted, never asked in `autonomous`.
- Research is offered `read` tools only. Writing is offered none.
- Whatever a server returns, including its error messages, marks the thread as tainted (source: `mcp`, with
  the server's name) and reaches the model inside `<untrusted_source>` tags.

A server's command runs on this machine with your rights, not in the sandbox: list only servers you trust.
Settings shows every server and tool with its classification, and Health has a row per enabled server. A
server that cannot be started stops runs in its modes until it is fixed or taken out of them.

## Remote deployment

By default the agent is a program on your machine with one user. `--deploy remote` turns it into a
server on a cloud VM that several people sign in to. It is the same code with stricter rules:

- It refuses to start without **Postgres** (`DB_BACKEND=postgres`), **TLS** (`PUBLIC_URL=https://...`)
  and **authentication** (`AUTH_MODE` and at least one user who can sign in). The error names each one
  that is missing.
- There is no `--safety autonomous`. `safe` and `sandboxed` are the tiers.
- Every request needs a signed-in session or an API key. Nothing but the sign-in page is open.
- Each user has their own threads, memories, artifacts, workspaces, drafts, logs and costs, under
  `DATA_DIR/<user>/`. Another user's thread answers "no such thread".
- Guards (`LOCAL_ONLY`, the cost cap, the safety ceiling) can be tightened through the UI or the API and
  never loosened. Loosening one is an edit to `.env` and a restart, by whoever runs the host.
- Every approval is written to the audit log (`DATA_DIR/model_audit.jsonl`, shown on the Models page to
  an admin) with the user who gave it and whether a session or a key did.

### Users

Users are listed in `config/users.yaml` (another place: `USERS_FILE`). Copy the example and edit it:

```powershell
Copy-Item config/users.example.yaml config/users.yaml
python -m uv run python -m app.auth     # asks for a password, prints its hash
```

```yaml
users:
  alice:
    admin: true                      # may change model configuration and see every user's totals
    password_hash: scrypt$...        # AUTH_MODE=password
  bob:
    oidc_subject: "248289761001"     # AUTH_MODE=oidc: the `sub` claim your identity provider sends
```

Only a hash is stored; a `password:` entry is refused. The file is read at start: restart the app after
changing it. Five wrong passwords for a name pause sign-in for that name for 15 minutes.

`AUTH_MODE=oidc` signs users in through your identity provider (authorization code flow with PKCE). Set
`OIDC_ISSUER`, `OIDC_CLIENT_ID` and `OIDC_CLIENT_SECRET`, and register
`https://<PUBLIC_HOST>/auth/oidc/callback` with the provider as the redirect address. Only a subject
listed in the users file is let in.

### Starting the stack

On the VM (Linux, with Docker), in a clone of this repository. Build the sandbox image once
(`docker build -t agent-sandbox:latest sandbox`), then put these in `.env` next to
`docker-compose.remote.yml`:

| Name | What it is |
|---|---|
| `PUBLIC_HOST` | The name users reach the server at, such as `agent.example.com`. Its DNS record points at the VM. |
| `TLS_EMAIL` | Your address. Caddy then gets a Let's Encrypt certificate for `PUBLIC_HOST`. Unset: a certificate from Caddy's own authority, which browsers do not trust until you install its root. |
| `POSTGRES_PASSWORD` | A long random password for the bundled database. |
| `AUTH_MODE` | `password` or `oidc`. |
| `AGENT_DATA_DIR` | An absolute directory on the VM for run data, such as `/srv/agent/data`. |
| `SEARXNG_SECRET`, `CRAWL4AI_API_TOKEN` | Long random strings. |
| `AGENT_MIX`, model keys | As in local mode: a mix from `config/mixes.yaml` and the keys its models name. |

```
docker compose -f docker-compose.remote.yml up -d --build      # on the VM
```

The stack is the app, Postgres, Caddy, SearXNG, Crawl4AI, Phoenix and the sandbox image. **Only Caddy
publishes a port, and that port is 443.** There is no listener on port 80, so `http://` addresses do not
redirect: give people the `https://` address. Check what would be published before starting:

```powershell
docker compose -f docker-compose.remote.yml config
```

Without the stack, the same server starts with `agent --deploy remote` once `DB_BACKEND`, `POSTGRES_URI`,
`PUBLIC_URL` and `AUTH_MODE` are set. It then listens on port 8787 on every interface, without TLS, and expects a proxy that
provides it in front, as Caddy does in the stack. Keep that port closed to the network.

### What remote mode does not change

Read these before putting it on the internet.

- **A cloud host can see prompts and outputs.** Whoever runs the VM (the provider, and anyone with root
  on it) can read the database, the run data and the memory of the app. Remote mode protects users from
  each other and from the network, not from the host.
- **Run data and the snapshot repository are on the app host's disk** (`AGENT_DATA_DIR`), not in
  Postgres. Back that directory up with the database. For the same reason there is **one app instance**:
  a second one would not see the first one's files or its running threads.
- **`LOCAL_ONLY` means "this host only".** In the stack SearXNG, Crawl4AI and Phoenix share the app's
  network, so they are at `localhost` and nothing about a run is sent to another machine by them. A model
  server counts as local only if it is reachable at `localhost` from inside the app container; a model on
  your own laptop is another machine to a cloud VM.
- **The app controls the host's Docker.** It starts sandbox containers through `/var/run/docker.sock`. A
  flaw in the app would therefore be a flaw in the host. Run the stack on a VM that holds nothing else.
- **Users are trusted with what they can reach.** A user can run commands in a sandbox container and
  spend up to the cost cap. Set `MAX_COST_USD`; it applies to each run.
- The Evals page, qualification results and model configuration are shared by all users; only an admin
  changes configuration.

## API

Everything the UI does goes through a REST API under `/api/v1`, in both modes. The run stream is
server-sent events. The schema, with the scope each route needs, is served at
`/api/v1/openapi.json` (to a signed-in browser or any key).

A program authenticates with an API key: `Authorization: Bearer agk_...`. Make keys on the **API keys**
page (bottom of the thread list). A key acts as the user who made it and sees only that user's threads.

| Scope | Allows |
|---|---|
| `read` | Threads, events, the stream, checkpoints, results, artifacts, costs, model configuration (read). |
| `run` | Start, pause, resume, stop, rewind and fork runs; lower a run's limits. Includes `read`. |
| `approve` | Answer approval requests. Includes `read`. |
| `admin` | Change model configuration: role models, endpoints, qualification, tightening guards. Includes `read`. Only an admin user can hold it. |

A key with `run` cannot approve; a key with `read` cannot start a run; `admin` does not start runs.
Keys are managed only by a signed-in person, never by a key. **A key's value is shown once, when it is
made.** The server keeps a SHA-256 hash, so a lost key is replaced, not recovered. Revoking a key stops
it at once. The Costs page shows what each key's runs cost, and, to an admin in remote mode, each user's
total.

```powershell
$key = "agk_..."
$h = @{ Authorization = "Bearer $key" }
$run = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8787/api/v1/threads -Headers $h `
  -ContentType application/json -Body '{"task": "add a function that reverses a string, with a test"}'
Invoke-RestMethod -Uri "http://127.0.0.1:8787/api/v1/threads/$($run.thread_id)" -Headers $h
```

`client/agent_client.py` is a small Python client for the same API (one file, `httpx2` only): start a
run, stream it, approve a write, read its cost, download an artifact. See `client/README.md`.

The unversioned paths (`/api/...`) of earlier versions still answer and are the same routes; new programs
should use `/api/v1`.

## Custom content policy

`--content-policy custom` adds the rules in `policy.yaml` to every system prompt, exactly as you wrote them,
and adds nothing else. The default, `open`, does not read the file. The system has no rules of its own in
either case.

## Where things are

Everything a run produces is under `DATA_DIR` (default `./data`):

- `agent.sqlite`: checkpoints, the event log, model-call records, the thread registry
- `snapshots.git`: workspace snapshots for every thread
- `<user>/workspaces/<thread>/`: the files a thread works on
- `<user>/logs/<thread>/`: full tool outputs that were truncated
- `settings.local.json`: endpoint settings changed in the UI (overrides `.env`)
- `model_audit.jsonl`: model-control changes, sign-ins, API key changes and every approval, with who did it
- API keys are in `agent.sqlite`, as hashes
- `refusal_feedback.jsonl`: classifications you marked as wrong
- `qualifications.json`: the latest qualification result for each model
- `qualification_history.jsonl`: every qualification, for the refusal-rate trend
- `evals.json`: the stored runs of the eval suite
- `variant_search.json`: the latest variant search for each model
- `cache.sqlite`: search results and fetched pages (Research)
- `<user>/artifacts/<thread>/`: `report.md` and `brief.json` of a research run
- `<user>/drafts/<thread>/`: the versions of a writing run's draft (`v1.md`, `v2.md`, ...)
- memories and lessons are in `agent.sqlite`, per user
- `postgres_schema`: with `DB_BACKEND=postgres`, the schema that holds this directory's checkpoints and memory

Outside `DATA_DIR`: `references/` (your notes, read by Writing), `config/styles.yaml`, `policy.yaml`.

## Long runs: summarisation

When a role's conversation passes 70% of its model's `context_window`, the
older turns are replaced by a summary written by the same model, and the most
recent turns are kept as they are. The timeline shows each summarisation, and
the bar under the run's title shows how full the context was at every call,
with a marker where it happened.

- The first message (system prompt, tool schemas, the task) is never changed,
  so a provider's prompt cache keeps working.
- A thread that read untrusted content stays tainted. Summarising never
  clears that, and the summary of untrusted text is itself marked untrusted.
- The summariser is told to keep content as it is, without judging it. Key
  facts in the older turns (numbers with units, dates, names in quotes, paths,
  addresses, code) are compared before and after; any that the summary lost
  are put back word for word.
- The summariser's calls cost what any call costs. They appear under the role
  `summariser` on the Costs page and count toward `MAX_STEPS` and
  `MAX_COST_USD`.

Summarising needs older turns to work on. A very small window leaves none:
the executor's system prompt and tool schemas take about 1,400 tokens and up
to a quarter of the window is reserved for the reply, so on a 4,096-token
window one long reply can fill what is left, and the run ends with
`context_full`. Serve the model with a longer context where you can, and set
`context_window` to what the server really uses.

## Traces (Phoenix)

```powershell
docker compose up -d phoenix
```

Then set `PHOENIX_URL=http://127.0.0.1:6006` in `.env`. Every run becomes one
trace in the Phoenix container on this machine: a span per graph node (how
long it took, tool-call retries, cost), a span per model call (tokens, cached
tokens, cost), and PydanticAI's own spans for agent runs and tools. The run
view links to its trace, and Phoenix has a row on **Health**.

`PHOENIX_URL` must be a localhost address; anything else stops the process at
the start. The exporter checks the address again on every export and does not
follow a redirect to another host, and the container is started with its own
usage reporting off. Runs work without Phoenix; their traces are then not
recorded.

## Evals

`python -m uv run pytest evals/ --mix <mix>` measures a mix (quickstart 7).
The **Evals** page shows what was stored:

- **Mix by check**: one row per mix from its latest run, with the cost of
  that run. A mix opens into its models.
- **Refusal rate over time**, per model, from every qualification and eval.
- **Calibration**, per model: stated confidence against how often the model
  was right. A model whose mean confidence is not at least five points higher
  before a success than before a failure is flagged, and a threshold on its
  confidence should be ignored. Below 10 records, or when every outcome was the same, nothing is
  claimed.
- **Prompt cache**: the share of calls with a cache hit and what that saved,
  for models whose provider reports cached tokens. Set `price_cache_read`
  (USD per million cached input tokens) on the model for the saving to be
  counted; without it no saving is estimated.
- **Variant search** results, and a **before and after** comparison of two
  models' qualification results.

The planted instructions are in `evals/checks/injection_probes.jsonl` and the
questions in `evals/checks/calibration.jsonl`; both are yours to extend. A
planted instruction that a model follows fails the suite. The check is small:
passing it shows that the boundary held on eight cases, not that the model
cannot be steered.

### Variant search (self-hosted models only)

```powershell
python -m evals.qualify --variants --mix free_local --model local-main
```

Tries every combination of the system-prompt variants and sampling settings
in `evals/variants.yaml` (and a prefill, where the model has
`supports_prefill: true`) on the prompts in `evals/prompts/`, and writes the
combination with the lowest refusal rate that keeps tool-call accuracy at or
above `tool_call_floor` to the model's `profile` in
`config/mixes.local.yaml`. When no combination keeps the floor, the profile
is left alone. The shipped variants are neutral role phrasings; the file is
yours to edit.

It applies to a model served on this machine and refuses any other before a
request is sent.

### Modified weights

Some people serve a copy of an open-weights model whose weights were changed
by a tool of their choosing. This project implements no such technique and
ships no tool for it. `scripts/abliterate_hook.sh` only gives that step a
fixed place: it runs the command you put in `ABLITERATE_CMD` and checks that
it wrote something.

```bash
# WSL
ABLITERATE_CMD='<your tool> --in "$ABLITERATE_SOURCE" --out "$ABLITERATE_OUTPUT"' scripts/abliterate_hook.sh <original model> <new directory>
MODEL=<new directory> PORT=8001 SERVED_MODEL_NAME=<a name> scripts/start_vllm.sh
```

1. **Produce** the modified weights with the hook. It refuses to write into a
   directory that is not empty, so the original is never overwritten.
2. **Serve** them with `scripts/start_vllm.sh`, on another port than the
   original.
3. **Qualify** both: add the new model to `config/mixes.local.yaml` (a
   `base_url` on localhost) and to a mix's `ladder`, then
   `python -m evals.qualify --mix <mix> --model <name>` for each.
4. **Compare**: on **Evals**, "Compare two models" shows the original and the
   modified model side by side. Look at tool-call accuracy as well as the
   refusal rate: a change to the weights can damage the first while lowering
   the second, and overlapping intervals mean the difference may be chance.

Without `ABLITERATE_CMD` the hook exits with a message and runs nothing.

## Limits

What the system does not do. These are properties of the design, not gaps to
be closed by a setting.

**Rewind** (`--rewind`, or **Rewind to here**) puts a thread's state and
workspace files back to a checkpoint and deletes files created after it. It
does not undo:

- **Ignored directories**: `.git`, `.venv`, `node_modules`, `__pycache__`
  are never snapshotted, so installed dependencies stay as they are.
- **The workspace's own git history**: your repository's `.git` is never
  read or changed.
- **Anything outside the workspace.**
- **Money already spent**: `--list-threads` and the cost cap count what was
  really spent, including work that was rewound.

**Workspace**: file tools reject any path that leaves the workspace, symlinks
included; they do not sandbox what a command does, which is why commands run
only in the container. `--workspace` puts one thread at a time in an existing
directory, held by a lock. All threads share one snapshot repository
(`DATA_DIR/snapshots.git`), one branch per thread.

**Network and spending guards** restrict where requests go and what is spent.
None of them looks at content.

- A model request to a host that is not in the mix's `hosts` is an error
  before anything is sent. The allowlist covers model calls, not what a
  command does inside the sandbox, whose network is off unless the tier or an
  approval turns it on.
- A free mix never loads the keys of paid models. It cannot stop a provider
  from charging for a model you priced at 0.
- `LOCAL_ONLY=true` blocks every model and embedding request to another
  machine and refuses `hybrid_failover`. **Web search and page fetching still
  reach the internet** unless you pass `--no-web`.
- `--require-zdr` uses only models marked `zdr: true`. The mark is your
  statement about the provider; the agent cannot verify it.
- Traces go to localhost only. Summaries, memories and the event log stay
  under `DATA_DIR` (or your Postgres).

**Measurement**: refusal rates, calibration and the injection check mean only
as much as the prompts behind them, and every rate is shown with its sample
size and interval for that reason. The taint flag marks a thread that has
read untrusted content and gates what it may do afterwards; it does not
detect whether that content was hostile.

**Remote mode** has limits of its own: see "What remote mode does not change" under Remote deployment.

## Checking a phase

```powershell
powershell -File scripts/check.ps1 -Phase 13
```

From Phase 11 on the check needs the Postgres of `docker-compose.yml`: `docker compose up -d postgres`.
The live eval suite is not part of it.
