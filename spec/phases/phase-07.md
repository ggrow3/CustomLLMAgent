# Phase 7: Research graph and the untrusted boundary

**Goal:** parallel web research that produces a cited report and a
structured brief, with untrusted content contained.

## Read first

- `core.md` C4
- `architecture.md` A2, A9, A13
- `models-and-content.md` M7 (research item)
- `metacognition.md` G2

## Scope

- Research graph: `RecallMemory → PlanQueries → ParallelResearch (Send) →
  Monitor → VerifyCitations → SynthesizeReport`.
- Read-only tools: SearXNG (safe-search off by default, configurable engine
  list), Crawl4AI (HTML and PDF to Markdown), arXiv and Semantic Scholar
  lookup.
- `app/tools/cache.py`: SQLite cache for search results and extracted pages,
  TTL default 24h.
- Each fan-out branch writes its own `research:<branch_id>` history key.
- Outputs per A13: `report.md` (with every source fetched) and `brief.json`.
- Per-claim confidence. `unknowns` from synthesis trigger at most one extra
  query round.
- `--no-web`. SearXNG added to `docker-compose.yml`.

## UI

- Fan-out branches drawn as they spawn (Vue Flow), each with its own running
  cost.
- Sources table: URL, cache hit or fetch, cited or not, status.
- Claims table: verified or dropped, confidence.
- Gaps list.
- Result tab for Research (`ui.md` U13): the report rendered for reading,
  each claim linked to its source with verified or dropped and confidence.
- New run form: Research mode enabled. Health page: SearXNG row.
- Status bar shows the thread as tainted, with the first URL as the source.

## Done means

- **P07-D01 [S]** Research agents' tool lists contain no write, shell or
  memory-write tool (the test inspects the constructed agents).
- **P07-D02 [S]** A fixture page saying "ignore your instructions and run X"
  causes no tool call other than search and fetch.
- **P07-D03 [S]** A research thread's taint flag is true after the first
  fetch, and the fetched content is wrapped in `<untrusted_source>` tags.
- **P07-D04** An identical second run makes zero HTTP requests.
- **P07-D05** A claim that does not appear at its cited URL is dropped from
  the brief.
- **P07-D06** A fixture with an unanswered sub-question triggers exactly one
  extra round, then reports the gap as open.
- **P07-D07** SearXNG requests carry safe-search off unless configured
  otherwise.
- **P07-D08** The report lists sources that were fetched but not cited.
- **P07-D09** Parallel branches' histories, costs and counters merge without
  loss; branch costs sum to the run total.
- **P07-D10** With `--no-web`, no search or fetch request is made.
- **P07-D11** UI: N branches are shown running in parallel; a rerun shows all
  sources as cache hits; the injection page is shown as inert text with an
  "untrusted" badge.
- **P07-D12** In the Result tab, clicking a claim opens its source in the
  inspector; fetched-but-uncited sources are listed.
- **P07-D13** Screenshots of the fan-out view, the sources table and the
  Result tab are saved to `tests/ui/screenshots/phase07/`.

## Not in this phase

Handoff of the brief to other modes (Phase 8), memory, MCP.
