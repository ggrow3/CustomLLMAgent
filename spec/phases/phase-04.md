# Phase 4: Inspector, approvals inbox, checkpoints, results

**Goal:** understand and steer a run: see exactly what each model call sent
and received, work through approvals quickly, travel through checkpoints, and
see what the run changed.

## Read first

- `ui.md` U6 (filtering), U7, U9, U11 (dynamic views), U13 (Coding), U16
- `architecture.md` A3, A4, A6, A9

## Scope

- Model call payloads persisted and served to the inspector (A4), with keys
  and auth headers removed.
- Server endpoints for the inbox (all pending items across threads) and for
  checkpoints, workspace diffs, rewind and fork.
- The combined workspace diff for a thread, from the shadow repo.

## UI

- **Inspector** (U7) for model calls, tool calls, approvals and snapshots.
  (Refusal and monitor details arrive with those features.)
- **Timeline filtering and search** (U6); clicking a graph node filters the
  timeline to it.
- **Approvals** (U9): the reason each call was gated, the per-thread queue,
  keyboard shortcuts, the cross-thread Inbox, tab-title count, opt-in browser
  notifications.
- **Checkpoints tab:** list with cumulative cost at each; state and workspace
  diff per checkpoint; rewind and fork buttons; fork tree (Vue Flow).
- **Sandbox output pane.**
- **Result tab for Coding** (U13): the combined diff with links back to
  timeline events.

## Done means

- **P04-D01** Selecting a model call shows the exact messages sent and the
  raw response, with model, host, tokens, cost and duration.
- **P04-D02 [S]** No inspector payload contains an API key or an
  authorization header, including for a request that failed.
- **P04-D03 [S]** Untrusted content shown in the inspector is rendered as
  text with an "untrusted" badge.
- **P04-D04** Selecting a tool call with a truncated result links to the full
  log and opens it.
- **P04-D05** The timeline can be filtered by event type and by node and
  searched by text; the filter is in the URL and survives a reload.
- **P04-D06** Every approval shows why it was gated. For a tainted thread it
  names the first taint source and time.
- **P04-D07** With three pending items in one thread, all three are listed
  and can be decided in sequence by keyboard. Enter alone does not approve.
- **P04-D08** The Inbox lists pending approvals from two different threads;
  the status-bar count and the tab title match; deciding an item removes it.
- **P04-D09** Browser notifications are off until the user enables them with
  a click.
- **P04-D10** Clicking a checkpoint shows the files as they were. Rewind and
  fork work from the UI; a fork appears as a new branch in the tree.
- **P04-D11** The checkpoint list shows cumulative cost, and rewinding does
  not reduce the thread's total spent.
- **P04-D12** The Coding Result tab shows one combined diff of everything the
  run changed; a hunk links to the event that made it.
- **P04-D13** The sandbox pane shows a command's output as it runs.
- **P04-D14** Screenshots of the inspector, the Inbox, the Checkpoints tab
  and the Result tab are saved to `tests/ui/screenshots/phase04/`.

## Not in this phase

Monitor, refusal handling, qualification, Research and Writing result views,
mixes, the full model-control UI, the cost dashboard.
