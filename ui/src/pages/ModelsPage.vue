<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { api, ApiError, priceText } from '../api'
import EndpointManager from '../components/EndpointManager.vue'
import NameList from '../components/NameList.vue'
import type { AuditRow, MixEntry, ModelEntry, ModelsView, Refusal } from '../models'
import { percent } from '../rates'

// Model control (`ui.md` U14). Every rule is the server's: this page sends a
// change and shows the answer, including the guard that refused it.
const view = ref<ModelsView | null>(null)
const audit = ref<AuditRow[]>([])
const state = ref<'loading' | 'ready' | 'error'>('loading')
const loadError = ref('')
const refusal = ref<Refusal | null>(null)
const notice = ref('')
const busy = ref(false)
const resetOpen = ref(false)
const ladders = reactive<Record<string, { ladder: string[]; escalation: string[] }>>({})
const guardForm = reactive({ cap: '', safety: '' })
let timer: number | undefined

function take(next: ModelsView, note = ''): void {
  view.value = next
  refusal.value = null
  notice.value = note
  for (const mix of next.mixes) ladders[mix.name] = { ladder: [...mix.ladder], escalation: [...mix.escalation] }
  guardForm.safety = next.guards.safety
  void loadAudit()
  // While a model is being qualified, its progress is read again.
  window.clearTimeout(timer)
  if (Object.keys(next.qualifying).length) timer = window.setTimeout(refresh, 1500)
}
function refuse(cause: unknown): void {
  const error = cause as ApiError
  refusal.value = { message: error.message, guard: error.body?.guard ?? null }
  notice.value = ''
}
async function refresh(): Promise<void> {
  try {
    const next = await api<ModelsView>('/api/models')
    take(next, notice.value)
  } catch {
    /* the next action reports it */
  }
}
async function loadAudit(): Promise<void> {
  try {
    audit.value = (await api<{ rows: AuditRow[] }>('/api/models/audit')).rows
  } catch {
    audit.value = []
  }
}
async function load(): Promise<void> {
  state.value = 'loading'
  try {
    take(await api<ModelsView>('/api/models'))
    state.value = 'ready'
  } catch (cause) {
    loadError.value = (cause as Error).message
    state.value = 'error'
  }
}
async function send(path: string, method: string, body: unknown, note: string): Promise<void> {
  busy.value = true
  try {
    take(await api<ModelsView>(path, method, body), note)
  } catch (cause) {
    refuse(cause)
    await refresh() // the pickers go back to what the server holds
    refusal.value = { message: (cause as ApiError).message, guard: (cause as ApiError).body?.guard ?? null }
  } finally {
    busy.value = false
  }
}

function setRole(mix: MixEntry, role: string, event: Event): void {
  const model = (event.target as HTMLSelectElement).value
  void send(`/api/models/mixes/${encodeURIComponent(mix.name)}/roles/${role}`, 'PUT', { model },
    `${mix.name}: the ${role} role now uses ${model}. New runs use it; a run under way keeps its models.`)
}
function saveLadder(mix: MixEntry): void {
  void send(`/api/models/mixes/${encodeURIComponent(mix.name)}/ladder`, 'PUT', ladders[mix.name],
    `${mix.name}: ladder saved.`)
}
function ladderChanged(mix: MixEntry): boolean {
  const now = ladders[mix.name]
  return !!now && (now.ladder.join('|') !== mix.ladder.join('|') || now.escalation.join('|') !== mix.escalation.join('|'))
}
async function reset(): Promise<void> {
  resetOpen.value = false
  await send('/api/models/reset', 'POST', {}, 'Reset to defaults: the shipped mixes apply again.')
}

// --- guards: stricter only ---------------------------------------------------
async function tighten(body: Record<string, unknown>, note: string): Promise<void> {
  busy.value = true
  try {
    await api('/api/models/guards', 'POST', body)
    take(await api<ModelsView>('/api/models'), note)
    guardForm.cap = ''
  } catch (cause) {
    refuse(cause)
  } finally {
    busy.value = false
  }
}
const tiersAtOrBelow = computed(() => {
  const g = view.value?.guards
  return g ? g.tiers.slice(0, g.tiers.indexOf(g.safety) + 1) : []
})

const names = computed(() => (view.value?.models ?? []).map((m) => m.name))
function entry(name: string): ModelEntry | undefined {
  return view.value?.models.find((m) => m.name === name)
}
// What the picker says about a model: where it runs, its price and its qualification.
function optionLabel(model: ModelEntry): string {
  const q = model.qualification
  const measured = q
    ? ` · refusals ${q.refusal ? percent(q.refusal.rate) : 'n/a'} (n=${q.prompts}) · tools ${percent(q.tool_accuracy)}`
    : ' · not qualified'
  return `${model.name}: ${model.model} @ ${model.host ?? '?'} · ${priceText(model.price_in, model.price_out)}${measured}`
}
function when(ts: number): string {
  return new Date(ts * 1000).toLocaleString()
}
function detailText(row: AuditRow): string {
  return Object.entries(row.detail).map(([key, value]) =>
    `${key}: ${typeof value === 'object' && value !== null ? JSON.stringify(value) : String(value)}`).join(' · ')
}

onMounted(load)
onBeforeUnmount(() => window.clearTimeout(timer))
</script>

<template>
  <div class="page" data-testid="models-page">
    <div class="inner wide">
      <div class="line" style="justify-content: space-between">
        <h1>Models</h1>
        <q-btn outline no-caps dense padding="xs md" icon="restart_alt" label="Reset to defaults"
          :disable="busy || !view?.overridden" data-testid="models-reset" @click="resetOpen = true" />
      </div>
      <div v-if="state === 'loading'" class="state" data-testid="models-loading">Loading the models…</div>
      <div v-else-if="state === 'error'" class="state error" data-testid="models-load-error">
        <p>The models could not be loaded: {{ loadError }}</p>
        <q-btn outline no-caps dense label="Retry" @click="load" />
      </div>
      <template v-else-if="view">
        <p class="muted">
          Shipped mixes: <span class="mono">{{ view.file }}</span>. Changes made here are written to
          <span class="mono" data-testid="models-local-file">{{ view.local_file }}</span>
          (<span data-testid="models-overridden">{{ view.overridden ? 'in use' : 'not present: defaults apply' }}</span>)
          and apply to new runs. A run that is under way keeps the models it started with.
        </p>
        <div v-if="refusal" class="refusal" role="alert" data-testid="models-refused">
          <b>Not changed.</b> <span data-testid="models-refused-text">{{ refusal.message }}</span>
          <span v-if="refusal.guard" class="guardname">Guard: <b data-testid="models-guard">{{ refusal.guard }}</b></span>
        </div>
        <p v-else-if="notice" class="okline" role="status" data-testid="models-notice">{{ notice }}</p>

        <h2 class="section">Guards</h2>
        <p class="muted" style="margin-top: 0">
          These can be made stricter here, and only that. Loosening one needs <span class="mono">.env</span> or the
          command line, and a restart. A stricter setting made here lasts until the server stops.
        </p>
        <table class="plain" data-testid="guards">
          <tbody>
            <tr data-testid="guard-local-only" :data-on="view.guards.local_only">
              <th>LOCAL_ONLY</th>
              <td>{{ view.guards.local_only ? 'on: no model or embedding request leaves this machine'
                : 'off: a mix may use the hosts it lists' }}</td>
              <td>
                <q-btn v-if="!view.guards.local_only" outline dense no-caps padding="xs sm" label="Turn on"
                  :disable="busy" data-testid="local-only-on"
                  @click="tighten({ local_only: true }, 'LOCAL_ONLY is on.')" />
              </td>
            </tr>
            <tr data-testid="guard-cost-cap">
              <th>Cost cap (MAX_COST_USD)</th>
              <td data-testid="cost-cap-value">{{ view.guards.max_cost_usd === null ? 'not set'
                : `$${view.guards.max_cost_usd} per run` }}</td>
              <td>
                <div class="line">
                  <q-input v-model="guardForm.cap" outlined dense type="number" step="any" label="Lower to ($)"
                    style="width: 9rem" data-testid="cost-cap-input" />
                  <q-btn outline dense no-caps padding="xs sm" label="Lower" :disable="busy || guardForm.cap === ''"
                    data-testid="cost-cap-lower"
                    @click="tighten({ max_cost_usd: Number(guardForm.cap) }, 'The cost cap was lowered.')" />
                </div>
              </td>
            </tr>
            <tr data-testid="guard-safety">
              <th>Loosest safety tier</th>
              <td data-testid="safety-value">{{ view.guards.safety }}</td>
              <td>
                <div class="line">
                  <select v-model="guardForm.safety" class="native" aria-label="Loosest safety tier a run may use"
                    data-testid="safety-select">
                    <option v-for="tier in tiersAtOrBelow" :key="tier" :value="tier">{{ tier }}</option>
                  </select>
                  <q-btn outline dense no-caps padding="xs sm" label="Tighten"
                    :disable="busy || guardForm.safety === view.guards.safety" data-testid="safety-tighten"
                    @click="tighten({ safety: guardForm.safety }, 'The safety tier was tightened.')" />
                </div>
              </td>
            </tr>
            <tr data-testid="guard-zdr">
              <th>--require-zdr</th>
              <td colspan="2">{{ view.guards.require_zdr ? 'on: only endpoints marked zdr are used'
                : 'off (set on the command line)' }}</td>
            </tr>
          </tbody>
        </table>

        <h2 class="section">Mixes</h2>
        <p v-if="!view.mixes.length" class="muted" data-testid="mixes-empty">The mixes file defines no mix.</p>
        <section v-for="mix in view.mixes" :key="mix.name" class="card" data-testid="mix-card" :data-mix="mix.name">
          <div class="line">
            <h3 style="margin: 0"><span class="mono" data-testid="mix-card-name">{{ mix.name }}</span></h3>
            <q-badge v-if="mix.active" color="primary" data-testid="mix-active">default for new runs</q-badge>
            <q-badge v-if="mix.free" outline color="positive">free: never loads a paid key</q-badge>
            <q-badge v-if="mix.changed" outline color="primary" data-testid="mix-changed">changed here</q-badge>
            <q-badge v-if="!mix.available" outline color="grey">not available yet</q-badge>
          </div>
          <p v-if="mix.description" class="muted" style="margin: 0.3rem 0">{{ mix.description }}</p>
          <p style="margin: 0.3rem 0">
            <span class="muted">Hosts its model requests may reach (set in the file):</span>
            <span class="mono" data-testid="mix-hosts"> {{ mix.hosts.join(', ') || 'none' }}</span>
          </p>
          <p v-if="mix.error && mix.available" class="muted" role="note" data-testid="mix-card-error">
            This mix does not resolve now: {{ mix.error }}
          </p>
          <template v-if="mix.available">
            <table class="plain">
              <thead><tr><th>Role</th><th>Model</th><th>In use now</th></tr></thead>
              <tbody>
                <tr v-for="role in view.slots" :key="role" data-testid="role-row" :data-role="role">
                  <th>{{ role }}</th>
                  <td>
                    <select class="native wide" :value="mix.roles[role]" :aria-label="`Model for the ${role} role of ${mix.name}`"
                      :disabled="busy || !!mix.env_roles[role]" data-testid="role-select"
                      @change="setRole(mix, role, $event)">
                      <option value="auto">auto: chosen from the qualification results</option>
                      <option v-for="model in view.models" :key="model.name" :value="model.name">
                        {{ optionLabel(model) }}
                      </option>
                    </select>
                    <span v-if="mix.env_roles[role]" class="muted" data-testid="role-env">
                      Set by {{ mix.env_roles[role] }} in the environment.
                    </span>
                  </td>
                  <td data-testid="role-resolved">
                    <template v-for="row in (mix.resolved?.roles ?? []).filter((r) => r.role === role)" :key="row.role">
                      <span class="mono">{{ row.model }}</span>
                      <span class="muted">{{ row.host }} · {{ row.is_local ? 'local' : 'cloud' }} ·
                        {{ priceText(entry(row.name)?.price_in, entry(row.name)?.price_out) }}</span>
                      <span class="muted" data-testid="role-ladder">then: {{ row.ladder.slice(1).join(', ') || 'no other model' }}</span>
                    </template>
                    <span v-if="!mix.resolved" class="muted">not resolved</span>
                  </td>
                </tr>
              </tbody>
            </table>
            <div class="grid2" data-testid="ladder-editor">
              <div>
                <div class="subhead">Ladder</div>
                <p class="muted" style="margin: 0 0 0.3rem">
                  More models a role may be moved to after a refusal, a rate limit or a stall. Qualified models
                  are tried in order of measured refusal rate.
                </p>
                <NameList v-model="ladders[mix.name].ladder" :choices="names" label="ladder" :disabled="busy"
                  data-testid="ladder-list" />
              </div>
              <div>
                <div class="subhead">Escalation order</div>
                <p class="muted" style="margin: 0 0 0.3rem">Weakest to strongest. Empty: the ladder's order.</p>
                <NameList v-model="ladders[mix.name].escalation" :choices="names" label="escalation order"
                  :disabled="busy" data-testid="escalation-list" />
              </div>
            </div>
            <div class="line" style="margin-top: 0.5rem">
              <q-btn color="primary" unelevated dense no-caps padding="xs md" label="Save ladder"
                :disable="busy || !ladderChanged(mix)" data-testid="ladder-save" @click="saveLadder(mix)" />
              <span v-if="mix.resolved?.dropped.length" class="muted" data-testid="mix-card-dropped">
                Kept out by a guard: {{ mix.resolved.dropped.map((d) => `${d.name} (${d.reason})`).join('; ') }}
              </span>
            </div>
          </template>
        </section>

        <h2 class="section">Endpoints</h2>
        <EndpointManager :view="view" @changed="take" @refused="(r) => { refusal = r; notice = '' }" />

        <h2 class="section">Refusals by model and role</h2>
        <p v-if="!view.refusals.length" class="muted" data-testid="refusals-empty">
          No classified model call is on record yet.
        </p>
        <table v-else class="plain" data-testid="refusal-counts">
          <thead><tr><th>Model</th><th>Role</th><th>Calls</th><th>Soft refusals</th><th>Hard refusals</th></tr></thead>
          <tbody>
            <tr v-for="row in view.refusals" :key="`${row.model}|${row.host}|${row.role}`" data-testid="refusal-row"
              :data-model="row.model" :data-role="row.role">
              <td><span class="mono">{{ row.model }}</span><span class="muted">{{ row.host }}</span></td>
              <td>{{ row.role }}</td>
              <td data-testid="refusal-calls">{{ row.calls }}</td>
              <td data-testid="refusal-soft">{{ row.soft }}</td>
              <td data-testid="refusal-hard">{{ row.hard }}</td>
            </tr>
          </tbody>
        </table>

        <h2 class="section">Audit log</h2>
        <p v-if="!audit.length" class="muted" data-testid="audit-empty">No model-control change has been made.</p>
        <table v-else class="plain" data-testid="audit-log">
          <thead><tr><th>When</th><th>Who</th><th>Change</th><th>Detail</th></tr></thead>
          <tbody>
            <tr v-for="(row, index) in audit" :key="index" data-testid="audit-row" :data-action="row.action">
              <td>{{ when(row.ts) }}</td>
              <td>{{ row.user }}</td>
              <td><b>{{ row.action }}</b></td>
              <td class="mono" data-testid="audit-detail">{{ detailText(row) }}</td>
            </tr>
          </tbody>
        </table>
      </template>
    </div>

    <q-dialog v-model="resetOpen">
      <q-card class="dialog" role="alertdialog" aria-labelledby="reset-title" data-testid="reset-confirm">
        <q-card-section>
          <h2 id="reset-title">Reset to defaults?</h2>
          <p>
            This deletes <span class="mono">{{ view?.local_file }}</span>: every change made on this page, and
            anything else in that file. The shipped mixes apply again.
          </p>
        </q-card-section>
        <q-card-actions align="right">
          <q-btn flat no-caps label="Cancel" @click="resetOpen = false" />
          <q-btn color="negative" unelevated no-caps label="Reset" data-testid="reset-accept" @click="reset" />
        </q-card-actions>
      </q-card>
    </q-dialog>
  </div>
</template>
