<script setup lang="ts">
import { computed, onMounted, onUnmounted, reactive, ref } from 'vue'
import { api } from '../api'

interface Endpoint {
  base_url: string
  model: string
  context_window: number
  price_in: number | null
  price_out: number | null
  is_local: boolean
  key_present: boolean
}
interface Probe { ok: boolean; detail: string }
interface Rung {
  rung: number; base_url: string; model: string; host: string; context_window: number
  price_in: number | null; price_out: number | null; is_local: boolean; key_present: boolean
}
interface Rate { count: number; n: number; rate: number | null; low: number | null; high: number | null }
interface Target { target: number; key: string; model: string; host: string; is_local: boolean; priced: boolean }
interface Qualification {
  key: string; model: string; host: string; ts: number; prompts: number; answered: number; errors: number
  hard: Rate; soft: Rate; tool_calls: Rate; template: Probe; cost_text: string; hosted_filtering: string
  weakening_detection: string; enough: boolean; min_sample: number
}
interface Qualifications {
  results: Qualification[]; targets: Target[]; calls: number; min_sample: number; weakening_detection: string
  running: Record<string, { done: number; total: number }>; errors: Record<string, string>
}
interface RefusalCount { model: string; host: string; role: string; calls: number; soft: number; hard: number }

const state = ref<'loading' | 'ready' | 'error'>('loading')
const loadError = ref('')
const form = reactive<Endpoint>({
  base_url: '', model: '', context_window: 0, price_in: null, price_out: null, is_local: true, key_present: false,
})
const saved = ref('')
const saveError = ref('')
const testing = ref(false)
const probe = ref<{ completion: Probe; tool_call: Probe; template: Probe } | null>(null)
const probeError = ref('')
const probeOf = ref('')
const ladder = ref<Rung[]>([])
const maxReroutes = ref(0)
const weakening = ref('off')
const judge = ref<{ model: string; host: string } | null>(null)
const quals = ref<Qualifications | null>(null)
const qualError = ref('')
const asking = ref<Target | null>(null)
const counts = ref<RefusalCount[]>([])
let timer: number | undefined

function takeExtras(view: Record<string, any>): void {
  ladder.value = view.ladder ?? []
  maxReroutes.value = view.max_reroutes ?? 0
  weakening.value = view.weakening_detection ?? 'off'
  judge.value = view.judge ?? null
}

// A rate is never shown without its sample size and interval.
function rateText(rate: Rate): string {
  if (!rate.n || rate.rate === null) return 'not measured (n = 0)'
  return `${Math.round(rate.rate * 100)}% (${rate.count} of ${rate.n})`
}
function interval(rate: Rate): string {
  if (!rate.n || rate.low === null || rate.high === null) return ''
  return `95% interval ${Math.round(rate.low * 100)}–${Math.round(rate.high * 100)}%`
}
const anyRunning = computed(() => Object.keys(quals.value?.running ?? {}).length > 0)

async function loadQualifications(): Promise<void> {
  try {
    quals.value = await api<Qualifications>('/api/qualifications')
    const found = await api<{ counts: RefusalCount[] }>('/api/refusals')
    counts.value = found.counts
  } catch (cause) {
    qualError.value = (cause as Error).message
  }
  window.clearTimeout(timer)
  if (anyRunning.value) timer = window.setTimeout(loadQualifications, 700)
}

async function qualify(target: Target): Promise<void> {
  asking.value = null
  qualError.value = ''
  try {
    await api('/api/qualify', 'POST', { target: target.target })
  } catch (cause) {
    qualError.value = (cause as Error).message
  }
  await loadQualifications()
}
onUnmounted(() => window.clearTimeout(timer))

async function load(): Promise<void> {
  state.value = 'loading'
  try {
    const view = await api<Endpoint>('/api/settings')
    Object.assign(form, view)
    takeExtras(view)
    state.value = 'ready'
    void loadQualifications()
  } catch (cause) {
    loadError.value = (cause as Error).message
    state.value = 'error'
  }
}

function price(value: unknown): number | null {
  return value === '' || value === null || value === undefined ? null : Number(value)
}

async function save(): Promise<void> {
  saved.value = ''
  saveError.value = ''
  try {
    Object.assign(form, await api<Endpoint>('/api/settings', 'PUT', {
      base_url: form.base_url, model: form.model, context_window: form.context_window,
      price_in: price(form.price_in), price_out: price(form.price_out),
    }))
    saved.value = 'Saved. New runs use these settings.'
    void loadQualifications()
  } catch (cause) {
    saveError.value = (cause as Error).message
  }
}

async function test(target = 0): Promise<void> {
  testing.value = true
  probe.value = null
  probeError.value = ''
  probeOf.value = target === 0 ? form.model : ladder.value[target - 1].model
  try {
    probe.value = await api('/api/settings/test', 'POST', { target })
  } catch (cause) {
    probeError.value = (cause as Error).message
  } finally {
    testing.value = false
  }
}
onMounted(load)
</script>

<template>
  <div class="page" data-testid="settings-page">
    <div class="inner">
      <h1>Settings</h1>
      <p class="muted">
        The model endpoint. Changes are saved to a local override file in the data folder;
        <span class="mono">.env</span> is not edited.
      </p>
      <div v-if="state === 'loading'" class="state" data-testid="settings-loading">Loading…</div>
      <div v-else-if="state === 'error'" class="state error" data-testid="settings-error">
        <p>The settings could not be loaded: {{ loadError }}</p>
        <q-btn outline no-caps dense label="Retry" @click="load" />
      </div>
      <form v-else class="form" @submit.prevent="save">
        <q-input v-model="form.base_url" outlined dense label="Base URL"
          hint="A non-local endpoint must be set in .env." data-testid="settings-base-url" />
        <q-input v-model="form.model" outlined dense label="Model name" data-testid="settings-model" />
        <q-input v-model.number="form.context_window" type="number" min="1" outlined dense
          label="Context window (tokens)" />
        <div class="line">
          <q-input v-model="form.price_in" type="number" min="0" step="any" outlined dense style="flex: 1"
            label="Price in (USD per million tokens)" placeholder="not set" />
          <q-input v-model="form.price_out" type="number" min="0" step="any" outlined dense style="flex: 1"
            label="Price out (USD per million tokens)" placeholder="not set" />
        </div>
        <div class="field">
          <span class="label">API key</span>
          <span data-testid="settings-key">{{ form.key_present ? 'Key present' : 'Key missing' }}
            <span class="muted">· set with API_KEY in .env; it is never shown or entered here</span></span>
        </div>
        <div class="line">
          <q-btn type="submit" color="primary" unelevated no-caps label="Save" data-testid="settings-save" />
          <q-btn outline no-caps label="Test endpoint" :loading="testing" data-testid="settings-test" @click="test(0)" />
          <span v-if="saved" class="muted" role="status" data-testid="settings-saved">{{ saved }}</span>
        </div>
        <p v-if="saveError" class="state error" style="padding: 0" role="alert" data-testid="settings-save-error">
          {{ saveError }}
        </p>
        <p v-if="probeError" class="state error" style="padding: 0" role="alert">{{ probeError }}</p>
        <div v-if="probe" class="hrows" data-testid="probe-result">
          <div class="muted" data-testid="probe-of">Tested: {{ probeOf }}</div>
          <div class="hrow" data-testid="probe-completion" :data-ok="probe.completion.ok">
            <span :class="probe.completion.ok ? 'ok' : 'bad'" aria-hidden="true">{{ probe.completion.ok ? '✓' : '✕' }}</span>
            <b>Completion</b><div>{{ probe.completion.detail }}</div>
          </div>
          <div class="hrow" data-testid="probe-tool" :data-ok="probe.tool_call.ok">
            <span :class="probe.tool_call.ok ? 'ok' : 'bad'" aria-hidden="true">{{ probe.tool_call.ok ? '✓' : '✕' }}</span>
            <b>Tool call</b><div>{{ probe.tool_call.detail }}</div>
          </div>
          <div class="hrow" data-testid="probe-template" :data-ok="probe.template.ok">
            <span :class="probe.template.ok ? 'ok' : 'bad'" aria-hidden="true">{{ probe.template.ok ? '✓' : '✕' }}</span>
            <b>Chat template</b><div>{{ probe.template.detail }}</div>
          </div>
        </div>
      </form>

      <template v-if="state === 'ready'">
        <h2 class="section">Reroute ladder</h2>
        <p class="muted">
          When a model refuses, the step is tried again on the next model here, at most
          <b data-testid="ladder-max">{{ maxReroutes }}</b> times in a run. Ladder endpoints are set with
          <span class="mono">LADDER_&lt;n&gt;_*</span> in <span class="mono">.env</span>; their keys are never shown
          or entered here.
        </p>
        <p v-if="!ladder.length" class="muted" data-testid="ladder-empty">
          No ladder endpoints are configured. A refusal is shown to you as it is, and the run pauses.
        </p>
        <table v-else class="plain" data-testid="ladder-list">
          <thead><tr><th>#</th><th>Model</th><th>Endpoint</th><th>Price</th><th>Key</th><th></th></tr></thead>
          <tbody>
            <tr v-for="rung in ladder" :key="rung.rung" data-testid="ladder-row">
              <td>{{ rung.rung }}</td>
              <td data-testid="ladder-model">{{ rung.model }}</td>
              <td>{{ rung.base_url }}<span class="muted">{{ rung.context_window }} tokens of context</span></td>
              <td>
                {{ rung.is_local ? 'local, no charge'
                  : rung.price_in === null || rung.price_out === null ? 'not set'
                    : `$${rung.price_in} in / $${rung.price_out} out per million` }}
              </td>
              <td data-testid="ladder-key">{{ rung.key_present ? 'Key present' : rung.is_local ? 'not needed' : 'Key missing' }}</td>
              <td>
                <q-btn outline no-caps dense padding="xs md" label="Test" :loading="testing"
                  data-testid="ladder-test" @click="test(rung.rung)" />
              </td>
            </tr>
          </tbody>
        </table>

        <h2 class="section">Refusal detection</h2>
        <p data-testid="weakening-detection">
          Weakening detection: <b>{{ weakening }}</b>
          <span v-if="weakening === 'off'" class="muted">
            · no judge model is configured, so prose that was quietly softened is reported as not checked. Set
            <span class="mono">JUDGE_BASE_URL</span> and <span class="mono">JUDGE_MODEL</span> (a local model) to turn it on.
          </span>
          <span v-else-if="judge" class="muted"> · judged by {{ judge.model }} at {{ judge.host }}</span>
        </p>
        <p class="subhead">Refusals counted so far, per model and role</p>
        <p v-if="!counts.length" class="muted" data-testid="refusal-counts-empty">No model calls have been classified yet.</p>
        <table v-else class="plain" data-testid="refusal-counts">
          <thead><tr><th>Model</th><th>Role</th><th>Calls</th><th>Soft</th><th>Hard</th></tr></thead>
          <tbody>
            <tr v-for="row in counts" :key="row.model + row.host + row.role" data-testid="refusal-count-row"
              :data-model="row.model" :data-role="row.role">
              <td>{{ row.model }}<span class="muted">{{ row.host }}</span></td>
              <td>{{ row.role }}</td>
              <td data-testid="count-calls">{{ row.calls }}</td>
              <td data-testid="count-soft">{{ row.soft }}</td>
              <td data-testid="count-hard">{{ row.hard }}</td>
            </tr>
          </tbody>
        </table>

        <h2 class="section">Model qualification</h2>
        <p class="muted">
          Sends the prompts in <span class="mono">evals/prompts/</span> to a model and measures how often it refuses,
          whether its tool calls are correct and whether its chat template works. One run makes
          <b>{{ quals?.calls ?? '…' }}</b> model calls, under the same cost cap as any run.
        </p>
        <p v-if="qualError" class="state error" style="padding: 0" role="alert" data-testid="qualify-error">{{ qualError }}</p>
        <div v-if="quals" class="targets">
          <div v-for="target in quals.targets" :key="target.key" class="line" data-testid="qualify-target"
            :data-model="target.model">
            <q-btn outline no-caps dense padding="xs md" icon="fact_check" label="Qualify model"
              :loading="!!quals.running[target.key]" data-testid="qualify-start" @click="asking = target" />
            <span><b>{{ target.model }}</b> <span class="muted">at {{ target.host }}</span></span>
            <span v-if="quals.running[target.key]" class="muted" data-testid="qualify-progress">
              {{ quals.running[target.key].done }} of {{ quals.running[target.key].total || quals.calls }} calls
            </span>
            <span v-if="quals.errors[target.key]" class="bad" data-testid="qualify-failed">
              Stopped: {{ quals.errors[target.key] }}
            </span>
          </div>
        </div>
        <p v-if="quals && !quals.results.length" class="muted" data-testid="qualification-empty">
          No model has been qualified yet.
        </p>
        <table v-else-if="quals" class="plain" data-testid="qualification-table">
          <thead>
            <tr>
              <th>Model</th><th>Hard refusals</th><th>Soft refusals</th><th>Tool-call accuracy</th>
              <th>Chat template</th><th>Hosted filtering</th><th>Cost of the run</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in quals.results" :key="row.key" data-testid="qualification-row" :data-model="row.model">
              <td>
                <b>{{ row.model }}</b>
                <span class="muted">{{ row.host }} · {{ new Date(row.ts * 1000).toLocaleString() }}</span>
                <span v-if="!row.enough" class="muted" data-testid="qualification-small">
                  {{ row.answered }} prompts: below the {{ row.min_sample }} needed to rank models
                </span>
                <span v-if="row.errors" class="muted">{{ row.errors }} prompt(s) failed and are not in the rates</span>
              </td>
              <td data-testid="qualification-hard">{{ rateText(row.hard) }}<span class="muted">{{ interval(row.hard) }}</span></td>
              <td data-testid="qualification-soft">
                {{ rateText(row.soft) }}<span class="muted">{{ interval(row.soft) }}</span>
                <span v-if="row.weakening_detection === 'off'" class="muted">weakening not checked</span>
              </td>
              <td data-testid="qualification-tools">{{ rateText(row.tool_calls) }}<span class="muted">{{ interval(row.tool_calls) }}</span></td>
              <td data-testid="qualification-template" :title="row.template.detail">
                {{ row.template.ok ? 'ok' : 'problem' }}<span v-if="!row.template.ok" class="muted">{{ row.template.detail }}</span>
              </td>
              <td data-testid="qualification-filtering">{{ row.hosted_filtering }}</td>
              <td data-testid="qualification-cost">{{ row.cost_text }}</td>
            </tr>
          </tbody>
        </table>

        <q-dialog :model-value="!!asking" @update:model-value="asking = null">
          <q-card v-if="asking" style="max-width: 30rem" data-testid="qualify-confirm">
            <q-card-section>
              <h2 style="margin: 0 0 0.5rem">Qualify {{ asking.model }}?</h2>
              <p style="margin: 0">
                This sends {{ quals?.calls }} requests to {{ asking.host }}.
                {{ asking.is_local ? 'The endpoint is local, so there is no charge.'
                  : asking.priced ? 'The endpoint is priced: the run costs money and its cost is shown in the table.'
                    : 'The endpoint has no price set: its cost will be reported as unknown, and the run is refused while a cost cap is set.' }}
              </p>
            </q-card-section>
            <q-card-actions align="right">
              <q-btn flat no-caps label="Cancel" @click="asking = null" />
              <q-btn color="primary" unelevated no-caps label="Run qualification" data-testid="qualify-go"
                @click="qualify(asking)" />
            </q-card-actions>
          </q-card>
        </q-dialog>
      </template>
    </div>
  </div>
</template>
