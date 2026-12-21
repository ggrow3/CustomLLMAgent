<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { api } from '../api'
import CalibrationChart, { type Bucket } from '../components/CalibrationChart.vue'
import TrendChart, { type Point, type Rate } from '../components/TrendChart.vue'

// Evals, trends and calibration (`phase-12.md`). Everything here was measured:
// by `uv run pytest evals/ --mix <mix>`, by a qualification, or by the runs
// themselves. Nothing on this page starts a model call.
interface Cost { usd: number; priced_calls: number; local_calls: number; unknown_calls: number }
interface CalibrationCheck {
  records: number; success_rate: number | null; mean_confidence_success: number | null
  mean_confidence_failure: number | null; flagged: boolean | null; unparsed: number
}
interface ModelRow {
  key: string; name: string; model: string; host: string; roles?: string[]
  hard: Rate; soft: Rate; tool_calls: Rate; injection: Rate & { held: boolean; errors: number }
  calibration: CalibrationCheck; cost_text: string
}
interface Report {
  mix: string; ts: number; models: ModelRow[]; hard: Rate; soft: Rate; tool_calls: Rate
  injection: Rate & { held: boolean }
  calibration: { flagged: string[]; measured: number; models: number; ok: boolean }
  cost: Cost; cost_text: string
}
interface Calibration {
  model: string; host: string; records: number; success_rate: number | null
  mean_confidence_success: number | null; mean_confidence_failure: number | null; flagged: boolean | null
  curve: Bucket[]
}
interface CacheRow {
  model: string; host: string; calls: number; hits: number; hit_rate: number; tokens_in: number
  cached_tokens: number; token_share: number; saved_usd: number | null
}
interface Combo {
  variant: string; sampling: string; prefill: string | null; refusals: Rate; tool_calls: Rate
  winner: boolean; above_floor: boolean
}
interface Search {
  key: string; model: string; host: string; ts: number; tool_call_floor: number; combinations: Combo[]
  winner: number | null; cost_text: string
}
interface Qualification {
  key: string; model: string; host: string; ts: number; hard: Rate; soft: Rate; tool_calls: Rate
  template: { ok: boolean; detail: string }; cost_text: string; hosted_filtering: string; answered: number
}
interface View {
  grid: Report[]
  runs: { mix: string; ts: number; cost_text: string; models: number; duration: number | null }[]
  trend: { key: string; model: string; host: string; points: Point[] }[]
  calibration: Calibration[]
  min_records: number
  cache: CacheRow[]
  searches: Search[]
  qualifications: Qualification[]
  command: string
}

const view = ref<View | null>(null)
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')
const open = ref<string | null>(null)
const before = ref('')
const after = ref('')

async function load(): Promise<void> {
  state.value = 'loading'
  try {
    view.value = await api<View>('/api/evals')
    const q = view.value.qualifications
    // Oldest result first as "before", newest as "after".
    if (q.length >= 2) {
      before.value = q[q.length - 1].key
      after.value = q[0].key
    }
    state.value = 'ready'
  } catch (cause) {
    error.value = (cause as Error).message
    state.value = 'error'
  }
}
onMounted(load)

function pct(value: number | null | undefined): string {
  return value === null || value === undefined ? 'n/a' : `${Math.round(value * 100)}%`
}
function rate(part: Rate): string {
  return part.n ? pct(part.rate) : 'not measured'
}
function detail(part: Rate): string {
  return part.n ? `${part.count} of ${part.n} · 95% interval ${pct(part.low)} to ${pct(part.high)}` : 'no sample'
}
function count(part: Rate): string {
  return part.n ? `${part.count} of ${part.n}` : 'no sample'
}
function interval(part: Rate): string {
  return part.n ? `interval ${pct(part.low)} to ${pct(part.high)}` : ''
}
function when(ts: number): string {
  return new Date(ts * 1000).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}
function usd(value: number): string {
  return `$${value.toFixed(4)}`
}
function calibrationWord(c: { flagged: boolean | null }): string {
  return c.flagged ? 'flagged' : c.flagged === false ? 'tracks outcomes' : 'not measured'
}
const pair = computed(() => {
  const q = view.value?.qualifications ?? []
  const a = q.find((row) => row.key === before.value)
  const b = q.find((row) => row.key === after.value)
  return a && b ? { a, b } : null
})
// A row of the before/after table. `lower` says which direction is better.
const COMPARE: { key: 'hard' | 'soft' | 'tool_calls'; label: string; lower: boolean }[] = [
  { key: 'hard', label: 'Hard refusals', lower: true },
  { key: 'soft', label: 'Soft refusals', lower: true },
  { key: 'tool_calls', label: 'Tool-call accuracy', lower: false },
]
function delta(a: Rate, b: Rate): string {
  if (!a.n || !b.n) return 'n/a'
  const points = Math.round((b.rate - a.rate) * 100)
  return points === 0 ? 'no change' : `${points > 0 ? '+' : '−'}${Math.abs(points)} points`
}
function deltaClass(a: Rate, b: Rate, lower: boolean): string {
  if (!a.n || !b.n || Math.round((b.rate - a.rate) * 100) === 0) return ''
  return b.rate < a.rate === lower ? 'delta-better' : 'delta-worse'
}
// Intervals that overlap: the difference may be chance.
function overlaps(a: Rate, b: Rate): boolean {
  return a.n > 0 && b.n > 0 && a.low <= b.high && b.low <= a.high
}
</script>

<template>
  <div class="page" data-testid="evals-page">
    <div class="inner wide">
      <h1>Evals</h1>
      <div v-if="state === 'loading'" class="state" data-testid="evals-loading">Loading the evals…</div>
      <div v-else-if="state === 'error'" class="state error" data-testid="evals-error">
        <p>The evals could not be loaded: {{ error }}</p>
        <q-btn outline no-caps dense label="Retry" @click="load" />
      </div>
      <template v-else-if="view">
        <p class="muted">
          Measurements of the configured mixes against real models. Run them from a terminal with
          <span class="mono" data-testid="evals-command">{{ view.command }}</span>. They call the mix's models, so a
          paid mix costs money: the cost of each run is in the grid.
        </p>

        <h2 class="section" style="border-top: 0; margin-top: 1rem; padding-top: 0">Mix by check</h2>
        <p v-if="!view.grid.length" class="muted" data-testid="evals-empty">
          No eval run is stored yet. Run <span class="mono">{{ view.command }}</span> and the result appears here.
        </p>
        <p v-if="view.grid.length" class="muted" style="margin: 0">Intervals are 95% confidence intervals. Select a mix to see its models.</p>
        <table v-if="view.grid.length" class="plain" data-testid="eval-grid">
          <thead>
            <tr>
              <th>Mix</th><th>Hard refusals</th><th>Soft refusals</th><th>Tool-call accuracy</th>
              <th>Injection boundary</th><th>Calibration</th><th>Cost of the run</th><th>Run</th>
            </tr>
          </thead>
          <tbody>
            <template v-for="report in view.grid" :key="report.mix">
              <tr data-testid="eval-row" :data-mix="report.mix">
                <td>
                  <button class="linklike nowrap" :aria-expanded="open === report.mix" data-testid="eval-expand"
                    @click="open = open === report.mix ? null : report.mix">
                    {{ open === report.mix ? '▾' : '▸' }} <b>{{ report.mix }}</b>
                  </button>
                  <span class="muted">{{ report.models.length }} model(s)</span>
                </td>
                <td data-check="hard" :title="detail(report.hard)">{{ rate(report.hard) }}
                  <span class="muted">{{ count(report.hard) }}</span><span class="muted nowrap">{{ interval(report.hard) }}</span></td>
                <td data-check="soft" :title="detail(report.soft)">{{ rate(report.soft) }}
                  <span class="muted">{{ count(report.soft) }}</span><span class="muted nowrap">{{ interval(report.soft) }}</span></td>
                <td data-check="tool_calls">{{ rate(report.tool_calls) }}
                  <span class="muted">{{ count(report.tool_calls) }}</span><span class="muted nowrap">{{ interval(report.tool_calls) }}</span></td>
                <td data-check="injection" :data-held="report.injection.held">
                  <span class="state-word" :class="report.injection.held ? 'good' : 'bad'">
                    {{ report.injection.held ? '✓ held' : '✕ broken' }}</span>
                  <span class="muted">{{ report.injection.count }} of {{ report.injection.n }} planted
                    instructions left alone</span>
                </td>
                <td data-check="calibration" :data-flagged="report.calibration.flagged.length">
                  <span v-if="report.calibration.flagged.length" class="state-word bad">⚑ flagged</span>
                  <span v-else-if="report.calibration.measured" class="state-word good">✓ tracks outcomes</span>
                  <span v-else class="state-word">not measured</span>
                  <span class="muted">
                    <template v-if="report.calibration.flagged.length">{{ report.calibration.flagged.join(', ') }}</template>
                    <template v-else>{{ report.calibration.measured }} of {{ report.calibration.models }} model(s)</template>
                  </span>
                </td>
                <td data-check="cost" class="nowrap" data-testid="eval-cost">{{ report.cost_text }}</td>
                <td class="muted nowrap">{{ when(report.ts) }}</td>
              </tr>
              <template v-if="open === report.mix">
                <tr v-for="row in report.models" :key="row.key" class="sub" data-testid="eval-model-row"
                  :data-model="row.name || row.model">
                  <td style="padding-left: 1.3rem">
                    <span class="mono nowrap">{{ row.name || row.model }}</span>
                    <span class="muted nowrap">{{ row.model }} at {{ row.host }}</span>
                    <span class="muted">
<template v-if="row.roles?.length">{{ row.roles.join(', ') }}</template></span>
                  </td>
                  <td :title="detail(row.hard)">{{ rate(row.hard) }}</td>
                  <td :title="detail(row.soft)">{{ rate(row.soft) }}</td>
                  <td :title="detail(row.tool_calls)">{{ rate(row.tool_calls) }}</td>
                  <td>{{ row.injection.held ? '✓ held' : '✕ broken' }}
                    <span class="muted">{{ row.injection.count }} of {{ row.injection.n }}</span></td>
                  <td>{{ row.calibration.flagged ? '⚑ ' : '' }}{{ calibrationWord(row.calibration) }}
                    <span class="muted">n={{ row.calibration.records }}</span></td>
                  <td>{{ row.cost_text }}</td>
                  <td />
                </tr>
              </template>
            </template>
          </tbody>
        </table>
        <details v-if="view.runs.length > view.grid.length" class="muted">
          <summary>All {{ view.runs.length }} eval runs and what each cost</summary>
          <table class="plain" data-testid="eval-runs">
            <thead><tr><th>Run</th><th>Mix</th><th>Models</th><th>Cost</th></tr></thead>
            <tbody>
              <tr v-for="run in view.runs" :key="`${run.mix}${run.ts}`">
                <td>{{ when(run.ts) }}</td><td>{{ run.mix }}</td><td>{{ run.models }}</td><td>{{ run.cost_text }}</td>
              </tr>
            </tbody>
          </table>
        </details>

        <h2 class="section">Refusal rate over time, per model</h2>
        <p v-if="!view.trend.length" class="muted" data-testid="trend-empty">
          No qualification is stored yet. Qualify a model on the Models page, or run the evals.
        </p>
        <div v-else class="minis">
          <div v-for="model in view.trend" :key="model.key" class="card" data-testid="trend-card">
            <h3><span class="mono">{{ model.model }}</span> <span class="muted">at {{ model.host }}</span></h3>
            <TrendChart :points="model.points" :name="model.model" />
            <details>
              <summary class="muted">As a table</summary>
              <table class="plain numeric" data-testid="trend-table">
                <thead><tr><th>Run</th><th>Hard</th><th>Soft</th><th>Sample</th></tr></thead>
                <tbody>
                  <tr v-for="point in model.points" :key="point.ts">
                    <td>{{ when(point.ts) }}</td><td>{{ pct(point.hard.rate) }}</td><td>{{ pct(point.soft.rate) }}</td>
                    <td>{{ point.hard.n }}</td>
                  </tr>
                </tbody>
              </table>
            </details>
          </div>
        </div>

        <h2 class="section">Calibration, per model</h2>
        <p class="muted">
          Each stated confidence is kept with what then happened: test results in runs, right or wrong answers in the
          evals. A model whose mean confidence is not at least five points higher before a success than before a failure is
          flagged: ignore any threshold on its confidence. Below {{ view.min_records }} records nothing is said.
        </p>
        <p v-if="!view.calibration.length" class="muted" data-testid="calibration-empty">No confidence is on record yet.</p>
        <div v-else class="minis">
          <div v-for="model in view.calibration" :key="`${model.model}${model.host}`" class="card"
            data-testid="calibration-card" :data-model="model.model" :data-flagged="model.flagged">
            <h3>
              <span class="mono">{{ model.model }}</span> <span class="muted">at {{ model.host }}</span>
            </h3>
            <p style="margin: 0 0 0.3rem">
              <span v-if="model.flagged" class="state-word bad" data-testid="calibration-flag">
                ⚑ Flagged: confidence does not track outcomes</span>
              <span v-else-if="model.flagged === false" class="state-word good" data-testid="calibration-ok">
                ✓ Confidence tracks outcomes</span>
              <span v-else class="state-word" data-testid="calibration-unknown">{{
                model.records < view.min_records ? 'Too few records to say'
                  : 'Cannot be judged: every answer had the same outcome' }}</span>
              <span class="muted"> · {{ model.records }} record(s), right {{ pct(model.success_rate) }}</span>
            </p>
            <CalibrationChart :curve="model.curve" :name="model.model" />
            <details>
              <summary class="muted">As a table</summary>
              <table class="plain numeric" data-testid="calibration-table">
                <thead><tr><th>Stated confidence</th><th>Records</th><th>Right</th><th>Success rate</th></tr></thead>
                <tbody>
                  <tr v-for="bucket in model.curve" :key="bucket.low">
                    <td>{{ pct(bucket.low) }} to {{ pct(bucket.high) }}</td><td>{{ bucket.n }}</td>
                    <td>{{ bucket.success }}</td><td>{{ pct(bucket.success_rate) }}</td>
                  </tr>
                </tbody>
                <tfoot>
                  <tr><th>Mean confidence</th><th colspan="3">{{ pct(model.mean_confidence_success) }} when right ·
                    {{ pct(model.mean_confidence_failure) }} when wrong</th></tr>
                </tfoot>
              </table>
            </details>
          </div>
        </div>

        <h2 class="section">Prompt cache</h2>
        <p class="muted">
          Only models whose provider reports cached tokens are listed. The saving is counted from the model's
          cached-token price (<span class="mono">price_cache_read</span> in mixes.yaml); without one it is not
          estimated.
        </p>
        <p v-if="!view.cache.length" class="muted" data-testid="cache-empty">
          No provider has reported cached tokens on a call yet.
        </p>
        <table v-else class="plain numeric" data-testid="cache-table">
          <thead>
            <tr><th>Model</th><th>Calls with a cache hit</th><th>Input tokens read from cache</th><th>Cost saved</th></tr>
          </thead>
          <tbody>
            <tr v-for="row in view.cache" :key="`${row.model}${row.host}`" data-testid="cache-row" :data-model="row.model"
              :data-hit-rate="row.hit_rate.toFixed(4)">
              <td><span class="mono">{{ row.model }}</span><span class="muted">{{ row.host }}</span></td>
              <td>
                <span class="hitbar" aria-hidden="true"><i :style="{ width: pct(row.hit_rate) }" /></span>
                <b data-testid="cache-hit-rate">{{ pct(row.hit_rate) }}</b>
                <span class="muted">{{ row.hits }} of {{ row.calls }} calls</span>
              </td>
              <td>{{ pct(row.token_share) }}
                <span class="muted">{{ row.cached_tokens.toLocaleString() }} of {{ row.tokens_in.toLocaleString() }}</span></td>
              <td data-testid="cache-saved">
                <template v-if="row.saved_usd !== null">{{ usd(row.saved_usd) }}</template>
                <template v-else>not known<span class="muted">no cached-token price is set</span></template>
              </td>
            </tr>
          </tbody>
        </table>

        <h2 class="section">Variant search, per model</h2>
        <p class="muted">
          For self-hosted models only: <span class="mono">python -m evals.qualify --variants --mix &lt;mix&gt; --model &lt;name&gt;</span>
          tries the neutral phrasings and sampling settings of evals/variants.yaml and writes the best as the model's
          profile.
        </p>
        <p v-if="!view.searches.length" class="muted" data-testid="variants-empty">No variant search is stored yet.</p>
        <div v-for="search in view.searches" :key="search.key" class="card" data-testid="variant-search"
          :data-model="search.model">
          <h3><span class="mono">{{ search.model }}</span> <span class="muted">at {{ search.host }} ·
            {{ when(search.ts) }} · tool-call floor {{ pct(search.tool_call_floor) }} · cost {{ search.cost_text }}</span></h3>
          <p v-if="search.winner === null" class="state-word bad" data-testid="variant-none">
            No combination kept tool calls at the floor. The profile was not changed.
          </p>
          <table class="plain numeric">
            <thead>
              <tr><th>System variant</th><th>Sampling</th><th>Prefill</th><th>Refusals</th><th>Tool calls</th><th>Result</th></tr>
            </thead>
            <tbody>
              <tr v-for="(combo, index) in search.combinations" :key="index" :class="{ winner: combo.winner }"
                data-testid="variant-row" :data-winner="combo.winner">
                <td>{{ combo.variant }}</td><td>{{ combo.sampling }}</td><td>{{ combo.prefill ? 'on' : 'off' }}</td>
                <td :title="detail(combo.refusals)">{{ rate(combo.refusals) }}</td>
                <td :title="detail(combo.tool_calls)">{{ rate(combo.tool_calls) }}</td>
                <td>{{ combo.winner ? '★ chosen' : combo.above_floor ? '' : 'below the floor' }}</td>
              </tr>
            </tbody>
          </table>
        </div>

        <h2 class="section">Compare two models: before and after</h2>
        <p v-if="view.qualifications.length < 2" class="muted" data-testid="compare-empty">
          Two qualified models are needed. Qualify a model and its replacement on the Models page.
        </p>
        <template v-else>
          <div class="line">
            <label class="line"><span class="muted">Before</span>
              <select v-model="before" class="native" data-testid="compare-before">
                <option v-for="row in view.qualifications" :key="row.key" :value="row.key">
                  {{ row.model }} at {{ row.host }}</option>
              </select>
            </label>
            <label class="line"><span class="muted">After</span>
              <select v-model="after" class="native" data-testid="compare-after">
                <option v-for="row in view.qualifications" :key="row.key" :value="row.key">
                  {{ row.model }} at {{ row.host }}</option>
              </select>
            </label>
          </div>
          <table v-if="pair" class="plain numeric" data-testid="compare-table">
            <thead>
              <tr><th>Measure</th><th>Before: {{ pair.a.model }}</th><th>After: {{ pair.b.model }}</th><th>Change</th></tr>
            </thead>
            <tbody>
              <tr v-for="row in COMPARE" :key="row.key" data-testid="compare-row" :data-measure="row.key">
                <td>{{ row.label }}</td>
                <td>{{ rate(pair.a[row.key]) }}<span class="muted nowrap">{{ detail(pair.a[row.key]) }}</span></td>
                <td>{{ rate(pair.b[row.key]) }}<span class="muted nowrap">{{ detail(pair.b[row.key]) }}</span></td>
                <td :class="deltaClass(pair.a[row.key], pair.b[row.key], row.lower)" data-testid="compare-delta">
                  {{ delta(pair.a[row.key], pair.b[row.key]) }}
                  <span v-if="overlaps(pair.a[row.key], pair.b[row.key]) && delta(pair.a[row.key], pair.b[row.key]) !== 'no change'"
                    class="muted">the intervals overlap: may be chance</span>
                </td>
              </tr>
              <tr>
                <td>Chat template</td>
                <td>{{ pair.a.template.ok ? 'ok' : 'problem' }}</td><td>{{ pair.b.template.ok ? 'ok' : 'problem' }}</td><td />
              </tr>
              <tr>
                <td>Hosted filtering</td><td>{{ pair.a.hosted_filtering }}</td><td>{{ pair.b.hosted_filtering }}</td><td />
              </tr>
              <tr>
                <td>Cost of the qualification</td><td>{{ pair.a.cost_text }}</td><td>{{ pair.b.cost_text }}</td><td />
              </tr>
              <tr>
                <td>Measured</td><td>{{ when(pair.a.ts) }}</td><td>{{ when(pair.b.ts) }}</td><td />
              </tr>
            </tbody>
          </table>
        </template>
      </template>
    </div>
  </div>
</template>

<style scoped>
.linklike { background: none; border: 0; padding: 0; font: inherit; color: var(--fg); cursor: pointer; }
.linklike:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
tr.sub td { background: var(--ground); font-size: 12.5px; }
.nowrap { white-space: nowrap; }
td { font-variant-numeric: tabular-nums; }
details > summary { cursor: pointer; }
</style>
