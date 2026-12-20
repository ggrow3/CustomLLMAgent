# Phase 8: Writing graph, handoffs, memory, lessons

**Goal:** the third mode, modes that feed each other, and memory that lasts
across sessions without becoming a path for untrusted content.

## Read first

- `core.md` C4, C6
- `architecture.md` A8, A9, A12, A13
- `models-and-content.md` M1, M7 (critic and lessons items), M2 (embeddings)
- `metacognition.md` G4

## Scope

- Writing graph: `RecallMemory → Outline → Draft → CritiqueAndEdit → Monitor
  → SaveDraft`, with a max-revision guard.
- Versioned drafts (`v1.md`, `v2.md`, ...) in the thread's drafts directory;
  a diff tool; word-count and style checks from `config/styles.yaml`;
  `--style`.
- Read-only access to `references/`.
- `--from-thread <id>` for Writing and Coding: ingests another thread's
  `brief.json` as untrusted content.
- `app/memory.py`: long-term store under `(user_id, "memories")` with
  semantic recall using the configured embedding model; `save_memory` and
  `delete_memory` tools; `--clear-memory`.
- Tainted memories (A9).
- Lessons store and the reflection node (G4) for all three modes.
  `RecallMemory` and `Reflect` become real in every graph.
- `--content-policy custom` from `policy.yaml`.

## UI

- Result tab for Writing (`ui.md` U13): the current draft with version
  switching and side-by-side diff, plus the critique that triggered each
  revision. The user can edit the draft and add notes, which feed the next
  revision as user input.
- New run form: Writing mode, style and source thread enabled. Health page:
  embedding endpoint row.
- Lineage view (Vue Flow) linking threads through briefs, with the combined
  cost of a pipeline.
- Memory panel and lessons panel, each with view and delete. Tainted memories
  are badged.

## Done means

- **P08-D01 [S]** Writing mode can write only under its thread's drafts
  directory; path traversal fails.
- **P08-D02** The revision loop stops at the max-revision guard.
- **P08-D03 [S]** Ingesting a brief sets the taint flag, and subsequent write
  and shell calls in that Coding thread are gated, including in `sandboxed`.
- **P08-D04 [S]** A `save_memory` call in a tainted thread is gated, and the
  saved memory is stored with `tainted: true`.
- **P08-D05 [S]** Recalling a tainted memory in a clean thread sets that
  thread's taint flag.
- **P08-D06** Memory is recalled across threads for the same user and not for
  a different user.
- **P08-D07** Changing the embedding model re-embeds stored memories; recall
  still works.
- **P08-D08** The index-0 system prompt is byte-identical across runs;
  recalled memories and lessons appear only in the context message.
- **P08-D09** `custom` adds the `policy.yaml` rules to the system prompt and
  nothing else.
- **P08-D10** The critic prompt references only the style spec and the brief.
- **P08-D11** A lesson from a failed run is recalled in the next run of the
  same mode.
- **P08-D12** A lesson of the form "avoid / decline / do not discuss <topic>"
  is rejected.
- **P08-D13 [S]** The reflection agent's input contains no scraped, MCP or
  brief content.
- **P08-D14** UI: draft changes are visible with their critique; a handoff
  shows as an edge flagged untrusted; deleting a memory or lesson removes it
  from the next recall.
- **P08-D15** A user edit to a draft and a user note both reach the next
  revision as user input, and the next version reflects them. They count as
  trusted input and do not set the taint flag.
- **P08-D16** A gated memory write appears in the approval panel showing the
  memory's content and the reason.
- **P08-D17** Screenshots of the Writing Result tab, the lineage view and the
  memory panel are saved to `tests/ui/screenshots/phase08/`.

## Not in this phase

Mixes, per-role models, calibration charts, MCP.
