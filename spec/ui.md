# UI

## U1. Stack and build

- Vue 3 + Vite + TypeScript, built to static assets in `ui/dist/` and served
  by the FastAPI backend in `app/server/`.
- One Vue 3 component library, chosen in Phase 3 after checking current docs,
  pinned, and used for every button, table, form, dialog and toast. No
  hand-rolled equivalents of components the library provides.
  **Chosen: Quasar 2 (MIT).** The library must be fully open source: PrimeVue
  5 was ruled out because it needs a licence key.
- Versions pinned in `ui/package.json`; Node version pinned in `ui/.nvmrc`
  and `engines`.
- The check command builds the frontend before running tests (`core.md` C7),
  so UI tests never run against stale assets.
- UI tests use Playwright against the fake model.
- Started with `--ui`. In local mode the server binds to `127.0.0.1` only and
  refuses any other address.

## U2. Local authentication

- On start the server generates a random token and prints a one-time URL
  containing it to the terminal.
- Opening that URL exchanges the token for an `HttpOnly`, `SameSite=Strict`
  session cookie. The token is then invalid.
- Every request checks that the `Host` header is `127.0.0.1:<port>` or
  `localhost:<port>` (defence against DNS rebinding).
- Every state-changing request additionally requires a CSRF header matching
  the session and an `Origin` header matching the server.
- The event stream is server-sent events authenticated by the cookie. It
  supports `Last-Event-ID`, so a reconnect resumes without loss or
  duplicates.
- No response ever contains an API key value.

## U3. Rendering rules

- Scraped content, MCP content and anything else untrusted is rendered as
  escaped text, never as HTML, and carries an "untrusted" badge. This
  includes the inspector (U7).
- The UI and the CLI consume the same event stream and call the same resume
  path. The UI adds no second way to approve or run anything.
- The UI never offers a control that loosens a guard. In particular there is
  no "approve all similar calls" option.

## U4. Layout

One shell, defined once in Phase 3. Later phases add content to these
regions; they do not add new top-level regions.

| Region | Holds |
|---|---|
| **Status bar** (top) | guard state (U10), cost header (U12), run controls (U8), inbox count (U9) |
| **Thread list** (left) | every thread with mode, status, cost and a "needs you" marker; a "New run" button |
| **Run view** (centre) | tabs for the open thread: Timeline (U6), Graph (U11), Result (U13), Checkpoints, and mode-specific tabs |
| **Inspector** (right) | details of whatever is selected in the run view (U7); collapsible |

Global pages reached from the status bar: Inbox, Models, Costs, Memory,
Settings, Health. Each view has a stable URL, so a thread, checkpoint or
event can be linked and survives a reload.

## U5. Start screen and health check

- **New run form:** mode, prompt, safety tier, content policy, and (as they
  arrive in later phases) style, source thread, mix and metacognition level.
  Options not yet available are shown disabled with the phase that adds them.
  `autonomous` requires a typed confirmation, mirroring the CLI flag.
- **Health page**, also shown on first launch: one row per dependency with
  pass or fail and a one-line fix. Rows: model endpoint reachable, API key
  present, Docker running, sandbox image built, and (as they arrive) SearXNG,
  embedding endpoint, Postgres, LiteLLM, Phoenix.
- A run cannot be started while a dependency it needs is failing; the form
  says which one.

## U6. Timeline and live output

- The timeline lists the thread's events in order: node transitions, model
  calls, tool calls, approvals, monitor decisions, refusals, snapshots.
- **Live output:** model text appears as it is generated, inside the model
  call's timeline entry, and settles into the final text when the call ends.
- **Filtering:** by event type and by node; collapse all events under a node;
  free-text search over event content. Filters are reflected in the URL.
- New events do not steal scroll position while the user is reading earlier
  ones; a "jump to latest" control appears instead.

## U7. Inspector

Selecting a timeline event shows its details in the inspector.

- **Model call:** the exact messages sent (index 0, the context message, the
  history), the raw response, model, host, tokens, cost, duration, and
  whether prompt caching hit.
- **Refusal classification:** the verdict (`none`, `soft`, `hard`), the
  reason (which rules matched, or the judge model's rationale), and a "this
  classification is wrong" button. That button appends the example and the
  user's corrected label to `DATA_DIR/refusal_feedback.jsonl`. It changes no
  behaviour by itself; the file is material for improving the fixture set.
- **Tool call:** arguments, result, and a link to the full log when the
  result was truncated.
- **Approval:** the pending call, why it was gated (U9), and who decided.
- **Monitor decision:** the signals that fired and their values.
- Payloads never contain API keys or auth headers.

## U8. Run controls

In the status bar for the open thread (`architecture.md` A14):

- **Stop:** cancels the in-flight model call or sandbox command and ends the
  run with status `stopped`. The run can be resumed.
- **Pause:** lets the current node finish, then parks the run. **Resume**
  continues it.
- **Tighten limits mid-run:** lower `MAX_STEPS`, `MAX_COST_USD` and the other
  limits for this run. They cannot be raised from the UI.

## U9. Approvals and the inbox

- **Approval panel:** the exact pending call (a diff for writes, the command
  for shell, the content for memory writes) with approve, edit and reject.
- **Why it was gated:** every approval states its reason: the safety tier, a
  network-enabled command, a memory write, or taint. For taint it names the
  source that first tainted the thread (a URL, MCP server, brief or memory)
  and when.
- **Queue:** when a thread has several pending items they are shown as a
  list and can be worked through without leaving the panel.
- **Keyboard:** approve, reject, edit, next and previous have shortcuts,
  listed in the panel. Approve needs a deliberate key, not Enter alone.
- **Inbox:** a page listing everything waiting on the user across all
  threads: approvals, `ask_human` questions, exhausted ladders, runs paused
  at `context_full`. The status bar shows the count.
- **Notifications:** the browser tab title shows the count. Browser
  notifications are offered once, on a user click, and are off by default.

## U10. Guard status bar

Always visible. Shows, for the open thread:

- safety tier,
- taint: clean or tainted, with the first source and time on hover,
- content policy,
- `LOCAL_ONLY` on or off,
- the active model, and from Phase 9 the active mix,
- run status (running, waiting on you, paused, stopped, finished, failed).

Each item appears in the phase that introduces its feature.

## U11. Graph and structure views

- **Static graph:** generated from the compiled graph with `get_graph()`,
  never hand-drawn. Laid out once with Mermaid.js (`securityLevel: 'strict'`);
  the nodes are then drawn with Vue Flow at those positions so they can be
  dragged (positions kept in the browser, with a reset). The active node is
  highlighted by toggling CSS classes on the drawn nodes, not by laying the
  graph out again. Clicking a node filters the timeline to it. The path the
  run has taken is shown on the graph (order, repeats, edges taken) and as a
  row of steps, each with how long it ran, and can be replayed; motion stops
  under `prefers-reduced-motion`. A thread with follow-ups shows one path per
  prompt.
- **Dynamic views** that are not part of the compiled graph (live research
  fan-out branches, the fork tree, thread lineage) use Vue Flow
  (`@vue-flow/core`). Confirm the package and pin it before use.

## U12. Cost display

Always visible while a thread is open.

- A header shows the current run's running total, updating per model call,
  with tokens in and out beside it.
- Each model call in the timeline shows its own tokens and cost.
- The three cost states from `architecture.md` A5 are shown distinctly: a
  dollar amount; "local, no charge" with tokens still counted; "price not
  set" with a link to set it. A total that includes any unpriced call reads
  "at least $X".
- Where no cost applies (fake model, all-local run), the header shows tokens
  and "no charge".
- Costs of refused-and-rerouted calls are shown separately within the total.

## U13. Result views

The Result tab shows what a run produced, per mode.

- **Coding:** one combined diff of everything the run changed in the
  workspace, from the first snapshot to the latest, with a file list. Each
  hunk links to the timeline event that made it.
- **Research:** the report rendered for reading. Each claim links to its
  source and shows verified or dropped and its confidence. Fetched-but-uncited
  sources are listed.
- **Writing:** the current draft, with version switching and side-by-side
  diff. The user can edit the draft directly and add notes; both are fed into
  the next revision as user input.

## U14. Model control

Phase 3 provides a settings panel for the single endpoint. Phase 10 provides
full control:

- Switch mix; change the model for any role; add, edit and remove endpoints
  with all fields from `models-and-content.md` M2.
- Test an endpoint (one completion, one tool-call probe, one chat-template
  check); qualify a model.
- Start a run, or fork a paused run, on a different mix or role model.

Rules:

- Edits are written to `config/mixes.local.yaml`, which overrides the shipped
  `mixes.yaml`. "Reset to defaults" deletes the override.
- API keys are never entered, returned or displayed. Endpoints reference an
  env var name; the UI shows only "key present" or "key missing".
- All guards are enforced server-side on every change. A change that would
  violate a guard is rejected with the guard's name.
- The UI may tighten `LOCAL_ONLY`, `MAX_COST_USD` and the safety tier. It may
  not loosen them; that requires CLI flags or `.env` and a restart.
- Adding a non-localhost endpoint needs an explicit confirm step and is
  recorded in an audit log shown in the UI.
- Model changes apply to new runs. Changing models on a paused thread forks
  from the current checkpoint; the original thread is untouched.

## U15. States, theme, accessibility

- Every view has explicit empty, loading and error states. An error state
  says what failed and offers retry; no view is ever blank.
- A lost connection to the server shows a banner and reconnects by itself.
- Light and dark themes; follows the system setting, with a manual toggle.
- Every action is reachable by keyboard, and every control has a label.

## U16. Screenshots

From Phase 3, each phase's UI tests save screenshots of that phase's main
views to `tests/ui/screenshots/phaseNN/`, in light theme at a fixed size.
The phase report lists them (`core.md` C8), so progress can be seen without
running anything.
