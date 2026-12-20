# Phase 3: UI shell, live run view, run controls

**Goal:** start, watch, stop and approve a run from a local web UI, built on
the existing event stream. This phase fixes the layout every later phase
builds into.

## Read first

- `core.md` C4, C7, C8
- `architecture.md` A3, A4, A5, A14
- `ui.md` U1–U6, U8, U10, U11 (static graph), U12, U14 (first sentence), U15,
  U16

## Scope

- `app/server/`: FastAPI backend serving `ui/dist/`, the event stream (SSE)
  and the action endpoints, with local authentication (U2).
- `ui/`: Vue 3 + Vite + TypeScript project with the chosen component library.
- `--ui` flag. The check command now builds the frontend first.
- Model output deltas on the event stream (A4).
- Run control: stop, pause, resume, tighten limits (A14), including Ctrl+C in
  the CLI.

## UI

- **Layout shell** (U4): status bar, thread list, run view with tabs,
  collapsible inspector region (its content arrives in Phase 4).
- **New run form and Health page** (U5).
- **Timeline** with live model output (U6, without filtering).
- **Graph tab:** the compiled Coding graph, active node highlighted (U11).
- **Approval panel**, basic: the pending call with approve, edit and reject.
- **Run controls** (U8).
- **Guard status bar** (U10) and **cost header** (U12).
- **Settings:** the single endpoint (base URL, model name, context window,
  prices, key present or missing) and a test button (one completion, one
  tool-call probe). Edits are written to a local override file, not `.env`.
- **States and theme** (U15). **Screenshots** (U16).

## Done means

- **P03-D01** The check command builds the frontend and the UI loads from
  `ui/dist/`.
- **P03-D02** The four layout regions are present; the thread list shows
  every thread with mode, status and cost; a thread's URL survives a reload.
- **P03-D03** The new run form starts a Coding run. Options from later phases
  are disabled and labelled with their phase.
- **P03-D04** The Health page reports the model endpoint, API key, Docker and
  sandbox image each as pass or fail with a fix hint. A run cannot start
  while a dependency it needs is failing.
- **P03-D05** Starting a run highlights graph nodes in order. The graph is
  rendered once; highlighting does not re-render it.
- **P03-D06** Model text appears in the timeline before the call completes.
  The final persisted text equals the concatenated deltas.
- **P03-D07** Stop cancels an in-flight model call and an in-flight sandbox
  command, leaves no partially written file, ends with status `stopped`, and
  the run can be resumed.
- **P03-D08** Pause lets the current node finish, then parks the run; resume
  continues it.
- **P03-D09** Ctrl+C in the CLI takes the same stop path and leaves the same
  state as the UI stop.
- **P03-D10 [S]** Limits can be lowered for a running thread from the UI and
  take effect; a request to raise one is rejected by the server.
- **P03-D11** Approve, edit and reject work from the UI. A run paused at the
  gate is still shown parked there after the server restarts. Approving in
  the UI and in the CLI produce identical results.
- **P03-D12** The status bar shows safety tier, taint state, content policy,
  active model and run status, and updates when taint is set.
- **P03-D13** The cost header updates after each model call and matches the
  CLI total. A localhost endpoint shows "local, no charge" with tokens. An
  unpriced remote endpoint shows "price not set" and the total reads "at
  least $X".
- **P03-D14** Changing the model name in settings and starting a run uses the
  new model. The test button reports success or the exact failure.
- **P03-D15 [S]** A state-changing request without the session cookie and
  CSRF header is rejected.
- **P03-D16 [S]** A request with a foreign `Origin`, or a `Host` other than
  `127.0.0.1:<port>` / `localhost:<port>`, is rejected.
- **P03-D17 [S]** The server refuses to bind to anything but `127.0.0.1`.
- **P03-D18 [S]** Untrusted content containing a `<script>` tag is rendered
  as text and does not execute.
- **P03-D19 [S]** No response contains the API key value.
- **P03-D20** After the event stream disconnects, reconnecting resumes from
  the last event ID with no lost and no duplicated events. A banner shows
  while disconnected.
- **P03-D21** The one-time start URL works once; a second use is rejected.
- **P03-D22** With the model endpoint down, the affected views show an error
  with retry, not a blank area.
- **P03-D23** Light and dark themes both render; the toggle persists.
- **P03-D24** Screenshots of the run view, the new run form and the Health
  page are saved to `tests/ui/screenshots/phase03/`.

## Not in this phase

The inspector's content, timeline filtering, the approvals queue and inbox,
checkpoints and fork tree, result views, Monitor, refusal handling, mixes,
the full model-control UI.
