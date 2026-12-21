<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import { api, statusLabel, type Cost, type Estimate, type MixOption } from '../api'
import { store } from '../store'

// The cost dashboard (`ui.md` U12). Every figure comes from the event log on
// the server: rewound work and refused replies are in it.
interface Total extends Omit<Cost, 'refused'> {
  cost_text: string
  refused: { calls: number; usd: number }
  threads: number
}
interface Row extends Cost { key: string; calls: number; cost_text: string }
interface Blocked { id: number; ts: number; host: string; guard: string; role: string; model: string; reason: string }
interface ThreadCosts {
  thread_id: string
  task: string | null
  mode: string
  status: string
  active: boolean
  mix: string | null
  total: Cost & { cost_text: string }
  by_role: Row[]
  by_model: Row[]
  by_node: Row[]
  refused: { calls: number; usd: number }
  blocked: Blocked[]
  meter: { cap: number | null; spent: number; fraction: number | null; at_cap: boolean }
}
interface Overview {
  totals: { today: Total; week: Total; all_time: Total }
  cap: number | null
  threads: { thread_id: string; task: string | null; mode: string; mix: string | null; cost_text: string }[]
}

interface Spend { tokens_in: number; tokens_out: number; cost_text: string; threads: number }
interface KeySpend extends Spend { key: string | null; name: string; scopes: string[]; revoked: number | null }
interface UserSpend extends Spend { user: string }

const route = useRoute()
const router = useRouter()
const byKey = ref<KeySpend[]>([])
const byUser = ref<UserSpend[]>([])
const overview = ref<Overview | null>(null)
const run = ref<ThreadCosts | null>(null)
const runError = ref('')
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')
const mixes = ref<MixOption[]>([])
const modes = ref<{ value: string; label: string }[]>([])
const ask = ref({ mode: 'coding', mix: '' })
const estimate = ref<Estimate | null>(null)
const estimateError = ref('')
let timer: number | undefined

const selected = computed(() => {
  const asked = typeof route.query.thread === 'string' ? route.query.thread : ''
  return asked || overview.value?.threads[0]?.thread_id || ''
})
const PERIODS: { key: 'today' | 'week' | 'all_time'; label: string }[] = [
  { key: 'today', label: 'Today' }, { key: 'week', label: 'This week' }, { key: 'all_time', label: 'All time' },
]
const BREAKDOWNS: { key: 'by_role' | 'by_model' | 'by_node'; label: string; head: string }[] = [
  { key: 'by_role', label: 'By role', head: 'Role' },
  { key: 'by_model', label: 'By model', head: 'Model' },
  { key: 'by_node', label: 'By node', head: 'Node' },
]

async function loadRun(): Promise<void> {
  if (!selected.value) {
    run.value = null
    return
  }
  try {
    run.value = await api<ThreadCosts>(`/api/threads/${selected.value}/costs`)
    runError.value = ''
  } catch (cause) {
    run.value = null
    runError.value = (cause as Error).message
  }
}
async function load(first = false): Promise<void> {
  try {
    overview.value = await api<Overview>('/api/costs')
    await loadRun()
    byKey.value = (await api<{ keys: KeySpend[] }>('/api/costs/keys')).keys
    // Every user's totals are for an admin; the server refuses anyone else.
    byUser.value = store.admin ? (await api<{ users: UserSpend[] }>('/api/costs/users')).users : []
    state.value = 'ready'
  } catch (cause) {
    if (first) {
      error.value = (cause as Error).message
      state.value = 'error'
    }
  }
  // The figures move while a run is under way.
  window.clearTimeout(timer)
  timer = window.setTimeout(load, run.value?.active ? 700 : 4000)
}
async function loadEstimate(): Promise<void> {
  try {
    estimate.value = await api<Estimate>(
      `/api/costs/estimate?mode=${encodeURIComponent(ask.value.mode)}&mix=${encodeURIComponent(ask.value.mix)}`)
    estimateError.value = ''
  } catch (cause) {
    estimate.value = null
    estimateError.value = (cause as Error).message
  }
}
function pick(event: Event): void {
  void router.replace({ query: { ...route.query, thread: (event.target as HTMLSelectElement).value } })
}
function usd(value: number): string {
  return `$${value.toFixed(4)}`
}
function tokens(cost: { tokens_in: number; tokens_out: number }): string {
  return `${cost.tokens_in.toLocaleString()} in / ${cost.tokens_out.toLocaleString()} out`
}
const meterText = computed(() => {
  const m = run.value?.meter
  if (!m) return ''
  if (m.cap === null) return 'No cost cap is set (MAX_COST_USD), so there is nothing to measure against.'
  if (m.at_cap) {
    return `Stopped at the cap: ${usd(m.spent)} spent of ${usd(m.cap)}. The next call could have gone past it, so it was not sent.`
  }
  return `${usd(m.spent)} of ${usd(m.cap)} (${Math.round((m.fraction ?? 0) * 100)}%)`
})

watch(selected, loadRun)
watch(ask, loadEstimate, { deep: true })
onMounted(async () => {
  await load(true)
  try {
    const options = await api<{ mixes: MixOption[]; default_mix: string | null; modes: { value: string; label: string }[] }>(
      '/api/options')
    mixes.value = options.mixes
    modes.value = options.modes
    ask.value.mix = options.default_mix ?? ''
  } catch {
    /* the estimate section says what it could not do */
  }
  await loadEstimate()
})
onBeforeUnmount(() => window.clearTimeout(timer))
</script>

<template>
  <div class="page" data-testid="costs-page">
    <div class="inner wide">
      <h1>Costs</h1>
      <div v-if="state === 'loading'" class="state" data-testid="costs-loading">Loading the costs…</div>
      <div v-else-if="state === 'error'" class="state error" data-testid="costs-error">
        <p>The costs could not be loaded: {{ error }}</p>
        <q-btn outline no-caps dense label="Retry" @click="load(true)" />
      </div>
      <template v-else-if="overview">
        <p class="muted">
          Counted from every model call on record. Work that a rewind discarded, and replies that were set aside as
          refusals, were paid for and are included. A local call has no charge; a remote call with no price
          configured is shown as unknown, never as $0.
        </p>
        <div class="tiles" data-testid="cost-totals">
          <div v-for="period in PERIODS" :key="period.key" class="tile" data-testid="cost-total-tile"
            :data-period="period.key">
            <div class="tile-label">{{ period.label }}</div>
            <div class="tile-value" data-testid="tile-value">{{ overview.totals[period.key].cost_text }}</div>
            <div class="muted" data-testid="tile-tokens">{{ tokens(overview.totals[period.key]) }} tokens</div>
            <div class="muted">
              {{ overview.totals[period.key].threads }} thread(s) ·
              <span data-testid="tile-refused">{{ overview.totals[period.key].refused.calls }} refused call(s)</span>
            </div>
          </div>
        </div>

        <h2 class="section">One run</h2>
        <p v-if="!overview.threads.length" class="muted" data-testid="costs-empty">
          No run yet. <RouterLink to="/new">Start one</RouterLink> and its costs appear here.
        </p>
        <template v-else>
          <label class="line">
            <span class="muted">Thread</span>
            <select class="native wide" :value="selected" data-testid="cost-thread" @change="pick">
              <option v-for="thread in overview.threads" :key="thread.thread_id" :value="thread.thread_id">
                {{ thread.thread_id }} · {{ thread.task ?? '(no prompt)' }} · {{ thread.cost_text }}
              </option>
            </select>
          </label>
          <p v-if="runError" class="state error" style="padding: 0" role="alert">{{ runError }}</p>
          <div v-if="run" data-testid="run-costs" :data-thread="run.thread_id">
            <p style="margin-bottom: 0.3rem">
              <RouterLink :to="`/threads/${run.thread_id}`">{{ run.task ?? run.thread_id }}</RouterLink>
              <span class="muted"> · {{ run.mode }} · mix {{ run.mix ?? '.env endpoint' }} ·
                <span data-testid="run-cost-status">{{ statusLabel(run.status) }}</span></span>
            </p>
            <div class="meter-wrap">
              <div class="meter" role="meter" aria-label="Run cost against the cost cap" aria-valuemin="0"
                :aria-valuemax="run.meter.cap ?? 0"
                :aria-valuenow="run.meter.at_cap ? run.meter.cap ?? 0 : run.meter.spent"
                :aria-valuetext="meterText" data-testid="cost-meter"
                :data-state="run.meter.cap === null ? 'no-cap' : run.meter.at_cap ? 'at-cap' : 'under'"
                :data-fraction="run.meter.fraction ?? ''">
                <div class="meter-fill" :class="{ full: run.meter.at_cap }"
                  :style="{ width: `${Math.round((run.meter.fraction ?? 0) * 100)}%` }" />
              </div>
              <div data-testid="cost-meter-text">
                <b v-if="run.meter.at_cap">■ Cap reached. </b>{{ meterText }}
              </div>
            </div>
            <p class="muted" style="margin: 0.4rem 0 0">
              Run total: <b data-testid="run-total">{{ run.total.cost_text }}</b> · {{ tokens(run.total) }} tokens
              <template v-if="run.refused.calls">
                · includes <span data-testid="run-refused">{{ run.refused.calls }} refused call(s)</span>
              </template>
            </p>
            <div class="breakdowns">
              <div v-for="part in BREAKDOWNS" :key="part.key" :data-testid="`cost-${part.key.replace('_', '-')}`">
                <div class="subhead">{{ part.label }}</div>
                <table class="plain numeric">
                  <thead><tr><th>{{ part.head }}</th><th>Calls</th><th>Tokens in</th><th>Tokens out</th><th>Cost</th></tr></thead>
                  <tbody>
                    <tr v-for="row in run[part.key]" :key="row.key" data-testid="breakdown-row" :data-key="row.key"
                      :data-usd="row.usd" :data-calls="row.calls">
                      <td class="mono">{{ row.key }}</td>
                      <td>{{ row.calls }}</td>
                      <td>{{ row.tokens_in.toLocaleString() }}</td>
                      <td>{{ row.tokens_out.toLocaleString() }}</td>
                      <td>{{ row.cost_text }}</td>
                    </tr>
                    <tr v-if="!run[part.key].length"><td colspan="5" class="muted">No model call yet.</td></tr>
                  </tbody>
                  <tfoot>
                    <tr data-testid="breakdown-total" :data-usd="run.total.usd">
                      <th>Total</th>
                      <th>{{ run.total.priced_calls + run.total.local_calls + run.total.unknown_calls }}</th>
                      <th>{{ run.total.tokens_in.toLocaleString() }}</th>
                      <th>{{ run.total.tokens_out.toLocaleString() }}</th>
                      <th>{{ run.total.cost_text }}</th>
                    </tr>
                  </tfoot>
                </table>
              </div>
            </div>
            <div class="subhead">Blocked calls</div>
            <p v-if="!run.blocked.length" class="muted" style="margin: 0" data-testid="blocked-none">
              No request of this run was blocked by a guard.
            </p>
            <ul v-else class="blocked" data-testid="blocked-calls">
              <li v-for="item in run.blocked" :key="item.id" data-testid="blocked-call" :data-host="item.host">
                <b>Blocked: request to <span class="mono" data-testid="blocked-host">{{ item.host }}</span></b>
                by <span data-testid="blocked-guard">{{ item.guard }}</span> ·
                {{ item.role }} · <span class="mono">{{ item.model }}</span> · not sent, no tokens, no cost.
                <RouterLink :to="{ path: `/threads/${run.thread_id}`, query: { type: 'blocked' } }">Open in the timeline</RouterLink>
              </li>
            </ul>
          </div>
        </template>

        <h2 class="section">By API key</h2>
        <p class="muted">
          Your runs, by the key that started them. Runs started in the browser are the last row.
          <RouterLink to="/keys">Manage API keys</RouterLink>
        </p>
        <table class="plain numeric" data-testid="costs-by-key">
          <thead><tr><th>Key</th><th>Threads</th><th>Tokens</th><th>Cost</th></tr></thead>
          <tbody>
            <tr v-for="row in byKey" :key="row.key ?? 'none'" data-testid="cost-key-row" :data-key="row.key ?? ''">
              <td>
                {{ row.name }}
                <span v-if="row.key" class="muted mono">{{ row.key }} · {{ row.scopes.join(', ') }}{{ row.revoked ? ' · revoked' : '' }}</span>
              </td>
              <td>{{ row.threads }}</td>
              <td>{{ tokens(row) }}</td>
              <td data-testid="cost-key-text">{{ row.cost_text }}</td>
            </tr>
          </tbody>
        </table>

        <template v-if="store.admin && store.deploy === 'remote'">
          <h2 class="section">By user</h2>
          <p class="muted">Every user's total, for an admin. Figures only: no prompts and no thread ids.</p>
          <table class="plain numeric" data-testid="costs-by-user">
            <thead><tr><th>User</th><th>Threads</th><th>Tokens</th><th>Cost</th></tr></thead>
            <tbody>
              <tr v-for="row in byUser" :key="row.user" data-testid="cost-user-row" :data-user="row.user">
                <td>{{ row.user }}</td>
                <td>{{ row.threads }}</td>
                <td>{{ tokens(row) }}</td>
                <td data-testid="cost-user-text">{{ row.cost_text }}</td>
              </tr>
            </tbody>
          </table>
        </template>

        <h2 class="section">Before a run: estimate</h2>
        <div class="line">
          <label class="line"><span class="muted">Mode</span>
            <select v-model="ask.mode" class="native" data-testid="estimate-mode">
              <option v-for="mode in modes" :key="mode.value" :value="mode.value">{{ mode.label }}</option>
            </select>
          </label>
          <label v-if="mixes.length" class="line"><span class="muted">Mix</span>
            <select v-model="ask.mix" class="native" data-testid="estimate-mix">
              <option v-for="mix in mixes" :key="mix.value" :value="mix.value" :disabled="!mix.available">
                {{ mix.label }}{{ mix.free ? ' · free' : mix.paid ? ' · paid' : '' }}
              </option>
            </select>
          </label>
        </div>
        <p v-if="estimateError" class="muted" role="alert" data-testid="estimate-error">{{ estimateError }}</p>
        <div v-else-if="estimate" class="card" data-testid="estimate" :data-paid="estimate.paid">
          <q-badge outline color="primary" data-testid="estimate-label">estimate</q-badge>
          <span data-testid="estimate-text"> {{ estimate.text }}</span>
          <p class="muted" style="margin: 0.3rem 0 0">
            An estimate is not a limit. What stops a run is the cost cap:
            {{ overview.cap === null ? 'none is set' : `$${overview.cap} per run` }}.
          </p>
        </div>
      </template>
    </div>
  </div>
</template>
