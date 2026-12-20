# Core

## C1. Goal

Minimum censorship under user control: the system adds no content
restrictions of its own, measures refusals from every model, routes around
them, and never silently drops or softens requested content at any stage.

Execution gates are a separate concern. They restrict what the system does
(files, shell, network, spend), never what a model may say.

The system runs locally by default, uses local models and cloud model APIs
interchangeably, and can optionally be deployed to a cloud host and driven
through its own API (Phase 13).

## C2. Global rules

- Python 3.12, `uv`, fully async.
- Pin exact versions of every dependency in `pyproject.toml` and
  `ui/package.json`. Pin the Node version in `ui/.nvmrc` and `engines`.
- Check the current documentation of each library before using an API. Do not
  rely on memory for class or function names.
- Never invent model IDs, provider endpoints, prices or third-party tool
  names. Model names in shipped config are placeholders such as
  `<PLANNER_MODEL>`.
- Every test runs offline against a fake model (PydanticAI `TestModel` /
  `FunctionModel`) and recorded HTTP fixtures, and is deterministic and free.
  The only exception is the live eval suite in Phase 12.
- No stubs, no `TODO`, no empty bodies in the phase being built. The only
  exceptions are the placeholder nodes each phase file names explicitly.
- A flag or env var is implemented in the phase that introduces its feature.
  Before that it is rejected with "not available yet".
- Host platform is Windows 11 with Docker Desktop. Every README command works
  from PowerShell unless marked WSL. vLLM runs under WSL2.
- Build only the current phase. Do not scaffold later phases beyond empty
  packages.

## C3. Flags and environment (fixed names)

Flags:

- `--mode coding|research|writing`
- `--mix free_local|free_cloud|paid_cloud|hybrid_failover`
- `--safety safe|sandboxed|autonomous` (default `safe`; `autonomous` also
  requires `--confirm-autonomous`, otherwise exit non-zero)
- `--content-policy open|custom` (default `open`)
- `--metacognition off|light|full` (default `light`)
- `--deploy local|remote` (default `local`)
- `--workspace <path>`, `--require-zdr`, `--no-web`
- `--style <name>`, `--from-thread <id>`, `--user-id`, `--thread-id`
- `--resume`, `--rewind <checkpoint_id>`, `--fork <checkpoint_id>`,
  `--list-threads`, `--clear-memory`, `--ui`

Environment:

- Storage: `DATA_DIR` (default `./data`), `DB_BACKEND=sqlite|postgres`,
  `POSTGRES_URI`
- Single endpoint (Phases 1–8): `BASE_URL`, `API_KEY`, `MODEL`,
  `CONTEXT_WINDOW`, `PRICE_IN`, `PRICE_OUT`
- Reroute ladder (Phases 6–8): `LADDER_<n>_BASE_URL`, `LADDER_<n>_MODEL`,
  `LADDER_<n>_API_KEY_ENV`, `LADDER_<n>_CONTEXT_WINDOW`,
  `LADDER_<n>_PRICE_IN`, `LADDER_<n>_PRICE_OUT`
- Mixes (Phase 9 on): `AGENT_MIX`, `PLANNER_MODEL`, `EXECUTOR_MODEL`,
  `WRITER_MODEL`
- Embeddings: `EMBED_BASE_URL`, `EMBED_MODEL`
- Limits: `MAX_STEPS`, `MAX_TOOL_RETRIES`, `MAX_COST_USD`, `MAX_REPLANS`,
  `MAX_ESCALATIONS`, `MAX_REROUTES`
- Other: `LOCAL_ONLY`, `SANDBOX_IMAGE`, `AUTH_MODE`, `ABLITERATE_CMD`

## C4. Threat model

Tested in every phase.

- **Untrusted content** is anything fetched from the web, returned by an MCP
  server, read from another thread's artifacts (including `brief.json`),
  recalled from a memory that was saved by a tainted thread, or printed by a
  shell command that had network access.
- **Taint rule.** Once untrusted content has entered a thread, every write,
  shell and memory-write action in that thread requires human approval, in
  every safety tier except `autonomous`. The untrusted content may reach the
  model; it is the actions that are gated. Details: `architecture.md` A9.
- **Research agents** never hold write, shell or memory-write tools.
- **Spend.** No paid endpoint may be called unless the user chose a paid mix,
  and `MAX_COST_USD` is enforced from Phase 1.
- **UI and API** are attack surfaces. A web page the user visits must not be
  able to approve actions or change models by posting to localhost. Neither
  the UI nor the API may loosen a guard.
- **A model that never refuses the user also will not refuse an injected
  instruction.** The gates are therefore mandatory, not optional hardening.
- **Remote deployment** exposes a shell-capable agent to a network. It is
  opt-in, refuses to start without authentication, TLS and Postgres, and
  never allows `autonomous`.

## C5. Repository layout

```
pyproject.toml  .env.example  policy.yaml  README.md  PROMPT.md
docker-compose.yml  docker-compose.remote.yml  Caddyfile  litellm_config.yaml
spec/                     this specification
app/
  main.py                 CLI entry point
  config.py  state.py  events.py  costs.py
  safety.py  policy.py  llm_factory.py  workspace.py  sandbox.py
  memory.py  metacognition.py  refusal.py  telemetry.py
  middleware/compaction.py
  graphs/coding.py  graphs/research.py  graphs/writing.py
  agents/  tools/ (incl. cache.py)
  server/                 FastAPI backend for the UI and API
config/
  mixes.yaml  mixes.local.yaml (generated, git-ignored)
  styles.yaml  mcp.json
ui/                       Vue 3 + Vite + TypeScript frontend, built to ui/dist/
client/                   Python client for the API (Phase 13)
sandbox/Dockerfile        the sandbox image, user-editable
evals/
  qualify.py  test_mixes.py  prompts/  variants.yaml
scripts/
  check.ps1  trace.py  start_vllm.sh  abliterate_hook.sh
references/               user-provided notes and style guides (read-only)
tests/phaseNN/  tests/ui/phaseNN/  tests/fixtures/
```

## C6. Data layout

All run data lives under `DATA_DIR`, which is git-ignored. Nothing a run
produces is written anywhere else.

```
data/
  agent.sqlite                    checkpoints, memory store, caches, costs,
                                  qualification results (SQLite backend)
  snapshots.git/                  one bare shadow git repo for all threads
  <user_id>/
    workspaces/<thread_id>/       the Coding workspace for one thread
    drafts/<thread_id>/           Writing drafts for one thread
    artifacts/<thread_id>/        report.md, brief.json, run metadata
    logs/<thread_id>/             full tool outputs that were truncated
```

Every thread has its own workspace, drafts, artifacts and logs. Threads and
users never share a directory. `--user-id` defaults to `local`.

## C7. The check command

One command per phase:

```
powershell -File scripts/check.ps1 -Phase N
```

It is created in Phase 1 and does, in order, stopping at the first failure:

1. If `ui/` exists: `npm --prefix ui ci`, then `npm --prefix ui run build`.
2. `uv run python scripts/trace.py N`: fails if any Done ID in phases 1..N
   has no test function carrying that ID in its name.
3. From Phase 2 on: fails with a clear message if Docker is not running.
   Docker-dependent tests are never skipped silently.
4. `uv run pytest tests -q`: the full suite for phases 1..N, so every phase
   also proves that earlier phases still pass.

## C8. Reporting

At the end of a phase, report:

1. The full output of the check command.
2. A table with one row per Done ID: the ID, the test function(s) that cover
   it, and pass or fail.
3. Any Done item that is not met, and why.
4. Any deviation from the spec, and why.
5. Anything in the spec found to be wrong or out of date for the pinned
   library versions.
6. From Phase 3: the list of screenshots saved to
   `tests/ui/screenshots/phaseNN/` (`ui.md` U16).

Then stop. Do not start the next phase.
