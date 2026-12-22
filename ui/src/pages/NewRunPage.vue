<script setup lang="ts">
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { RouterLink, useRouter } from 'vue-router'
import { api, ApiError, type Estimate, type MetaFeature, type MixOption } from '../api'
import { refreshThreads } from '../store'

interface Option { value: string; label: string; phase: number | null }
interface Tier { value: string; label: string; allowed: boolean }
interface Options {
  modes: Option[]
  content_policies: Option[]
  later: { name: string; phase: number }[]
  safety: Tier[]
  ceiling: string
  metacognition: string
  metacognition_features: MetaFeature[]
  styles: { value: string; label: string; description: string }[]
  default_style: string | null
  style_error: string | null
  custom_policy: { rules: string[]; error: string | null; file: string }
  source_threads: { value: string; label: string; mode: string }[]
  mixes: MixOption[]
  default_mix: string | null
}
interface Row { id: string; name: string; ok: boolean; detail: string; fix: string }

const router = useRouter()
const options = ref<Options | null>(null)
const rows = ref<Row[]>([])
const needs = ref<Record<string, string[]>>({})
const refused = ref<Row[] | null>(null) // what the server named when it refused to start
const state = ref<'loading' | 'ready' | 'error'>('loading')
const loadError = ref('')
const error = ref('')
const starting = ref(false)
const form = reactive({
  task: '', mode: 'coding', safety: 'safe', content_policy: 'open', confirm: '', style: '', from_thread: '',
  mix: '',
})
// What a run on the chosen mix is likely to cost. Asked of the server; shown as an estimate.
// The metacognition features of this run. They start at the server level's defaults.
const features = reactive<Record<string, boolean>>({})
// Only what differs from the defaults is sent, so an untouched form starts a run exactly as before.
// A feature that needs another one is switched off with it.
function missing(feature: MetaFeature): MetaFeature[] {
  const all = options.value?.metacognition_features ?? []
  return all.filter((other) => feature.requires.includes(other.id) && !features[other.id])
}
function usable(feature: MetaFeature): boolean {
  return feature.available && !missing(feature).length
}
watch(features, () => {
  for (const feature of options.value?.metacognition_features ?? []) {
    if (features[feature.id] && missing(feature).length) features[feature.id] = false
  }
})
const featureGroups = computed(() => {
  const all = options.value?.metacognition_features ?? []
  return [
    { id: 'level', title: 'Set by the server level', items: all.filter((f) => f.group === 'level') },
    { id: 'extra', title: 'Extras, off until you switch them on', items: all.filter((f) => f.group === 'extra') },
  ].filter((group) => group.items.length)
})
const featureChanges = computed(() => {
  const changed = (options.value?.metacognition_features ?? []).filter((f) => features[f.id] !== f.default)
  return changed.length ? Object.fromEntries(changed.map((f) => [f.id, features[f.id]])) : null
})
const estimate = ref<Estimate | null>(null)
const chosenMix = computed(() => options.value?.mixes.find((m) => m.value === form.mix) ?? null)
async function loadEstimate(): Promise<void> {
  estimate.value = null
  if (!chosenMix.value?.available) return
  const asked = `${form.mode}|${form.mix}`
  try {
    const got = await api<Estimate>(
      `/api/costs/estimate?mode=${encodeURIComponent(form.mode)}&mix=${encodeURIComponent(form.mix)}`)
    if (asked === `${form.mode}|${form.mix}`) estimate.value = got
  } catch {
    estimate.value = null // the start button reports what is wrong with the mix
  }
}
watch(() => [form.mode, form.mix], loadEstimate)
const styleOptions = computed(() => (options.value?.styles ?? []).map((s) => ({
  value: s.value, label: s.description ? `${s.label}: ${s.description}` : s.label,
})))
const sourceOptions = computed(() => [
  { value: '', label: 'None' },
  ...(options.value?.source_threads ?? []).map((t) => ({ value: t.value, label: `${t.label} (${t.value})` })),
])
const takesBrief = computed(() => form.mode === 'writing' || form.mode === 'coding')
const policyBroken = computed(() => form.content_policy === 'custom' && !!options.value?.custom_policy.error)

const TIER_HELP: Record<string, string> = {
  safe: 'asks before every write and command',
  sandboxed: 'writes and sandboxed commands run without asking',
  autonomous: 'nothing is asked',
}
// What this mode needs that is failing now.
const failing = computed<Row[]>(
  () => refused.value ?? rows.value.filter((row) => !row.ok && (needs.value[form.mode] ?? []).includes(row.id)),
)
watch(() => form.mode, () => (refused.value = null))
const blocked = computed(() => failing.value.length > 0)
const PROMPTS: Record<string, string> = {
  coding: 'What should the agent do in its workspace?',
  research: 'What should be researched? The run searches the web and writes a cited report.',
  writing: 'What should be written? The run outlines, drafts, and revises against the style.',
}
const canStart = computed(
  () => !blocked.value && !starting.value && form.task.trim().length > 0 && !policyBroken.value &&
    (!form.mix || !!chosenMix.value?.available) &&
    (form.safety !== 'autonomous' || form.confirm === 'autonomous'),
)

async function load(): Promise<void> {
  state.value = 'loading'
  try {
    const [opts, health] = await Promise.all([
      api<Options>('/api/options'),
      api<{ rows: Row[]; blocking: Record<string, string[]> }>('/api/health'),
    ])
    options.value = opts
    form.style = opts.default_style ?? ''
    form.mix = opts.default_mix ?? ''
    for (const feature of opts.metacognition_features) features[feature.id] = feature.default
    rows.value = health.rows
    // Every row a mode needs; the server lists the ones failing now.
    needs.value = Object.fromEntries(Object.entries(health.blocking).map(([mode, ids]) => [mode, ids]))
    state.value = 'ready'
  } catch (cause) {
    loadError.value = (cause as Error).message
    state.value = 'error'
  }
}

async function submit(): Promise<void> {
  if (!canStart.value) return
  error.value = ''
  starting.value = true
  try {
    const result = await api<{ thread_id: string }>('/api/threads', 'POST', {
      ...form, mix: form.mix || null, style: form.mode === 'writing' ? form.style : null,
      from_thread: takesBrief.value ? form.from_thread || null : null,
      ...(featureChanges.value ? { metacognition: featureChanges.value } : {}),
    })
    await refreshThreads()
    await router.push(`/threads/${result.thread_id}`)
  } catch (cause) {
    error.value = (cause as Error).message
    if (cause instanceof ApiError && cause.body.failing) refused.value = cause.body.failing
  } finally {
    starting.value = false
  }
}
onMounted(load)
</script>

<template>
  <div class="page" data-testid="new-run-page">
    <div class="inner">
      <h1>New run</h1>
      <div v-if="state === 'loading'" class="state" data-testid="new-run-loading">Loading…</div>
      <div v-else-if="state === 'error'" class="state error" data-testid="new-run-error">
        <p>The form could not be loaded: {{ loadError }}</p>
        <q-btn outline no-caps dense label="Retry" @click="load" />
      </div>
      <form v-else-if="options" class="form" @submit.prevent="submit">
        <div class="field">
          <span id="mode-label" class="label">Mode</span>
          <div class="choices" role="radiogroup" aria-labelledby="mode-label">
            <div v-for="mode in options.modes" :key="mode.value" class="choice" :class="{ off: mode.phase }"
              data-testid="mode-option" :data-value="mode.value">
              <q-radio v-model="form.mode" :val="mode.value" :label="mode.label" :disable="!!mode.phase" dense />
              <small v-if="mode.phase">arrives in Phase {{ mode.phase }}</small>
            </div>
          </div>
        </div>
        <div class="field">
          <label for="task">Prompt</label>
          <q-input v-model="form.task" for="task" type="textarea" outlined rows="5"
            :placeholder="PROMPTS[form.mode]" data-testid="task-input" />
        </div>
        <div v-if="form.mode === 'writing'" class="field" data-testid="style-field">
          <label for="style">Style</label>
          <q-select v-model="form.style" for="style" :options="styleOptions" emit-value map-options outlined dense
            options-dense data-testid="style-select" />
          <span v-if="options.style_error" class="hint" role="alert" data-testid="style-error">
            {{ options.style_error }}
          </span>
          <span v-else class="hint">
            From <span class="mono">config/styles.yaml</span>. The critic judges each draft against this style
            and your prompt, and against nothing else.
          </span>
        </div>
        <div v-if="takesBrief" class="field" data-testid="source-field">
          <label for="source-thread">Source thread</label>
          <q-select v-model="form.from_thread" for="source-thread" :options="sourceOptions" emit-value map-options
            outlined dense options-dense data-testid="source-select" />
          <span v-if="form.from_thread" class="hint" data-testid="source-untrusted">
            The run starts from that thread's research brief. The brief was written from web pages, so it is
            untrusted: this thread is marked as tainted from its first step, and every write, command and memory
            write then asks you first (in every tier except autonomous).
          </span>
          <span v-else-if="!options.source_threads.length" class="hint" data-testid="source-none">
            No thread has a brief yet. A finished Research run writes one.
          </span>
          <span v-else class="hint">Optional: start from the brief of a finished Research run.</span>
        </div>
        <div v-if="options.mixes.length" class="field" data-testid="mix-field">
          <label for="mix">Model mix</label>
          <select id="mix" v-model="form.mix" class="native" data-testid="mix-select">
            <option v-if="!options.default_mix" value="">The endpoint from .env</option>
            <option v-for="mix in options.mixes" :key="mix.value" :value="mix.value" :disabled="!mix.available">
              {{ mix.label }}{{ mix.default ? ' (default)' : '' }}{{ mix.free ? ' · free' : mix.paid ? ' · paid' : '' }}{{
                mix.available ? '' : ' · unavailable' }}
            </option>
          </select>
          <span v-if="chosenMix && !chosenMix.available" class="hint" role="alert" data-testid="mix-error">
            {{ chosenMix.error }}
          </span>
          <span v-else-if="estimate" class="hint" data-testid="run-estimate" :data-paid="estimate.paid">
            {{ estimate.text }}
            <template v-if="estimate.paid && estimate.cap !== null"> The run stops at the cost cap of ${{ estimate.cap }}.</template>
            <template v-else-if="estimate.paid"> No cost cap is set (MAX_COST_USD).</template>
          </span>
          <span class="hint">
            Which model serves each role. Edit the mixes on the <RouterLink to="/models">Models page</RouterLink>.
          </span>
        </div>
        <div class="field">
          <span id="safety-label" class="label">Safety tier</span>
          <div class="choices" role="radiogroup" aria-labelledby="safety-label">
            <div v-for="tier in options.safety" :key="tier.value" class="choice" :class="{ off: !tier.allowed }"
              data-testid="safety-option" :data-value="tier.value">
              <q-radio v-model="form.safety" :val="tier.value" :label="tier.label" :disable="!tier.allowed" dense />
              <small>{{ TIER_HELP[tier.value] }}</small>
            </div>
          </div>
          <span v-if="form.mode === 'writing'" class="hint" data-testid="writing-tier-note">
            The writer has read-only tools. Drafts are saved by the run itself, only under this thread's drafts
            directory.
          </span>
          <span v-if="form.mode === 'research'" class="hint" data-testid="research-tier-note">
            Research agents have no tool that writes a file or runs a command, so the tier does not change what
            they can do. What they read from the web is untrusted.
          </span>
          <span class="hint">
            The server was started with <span class="mono">--safety {{ options.ceiling }}</span>. A looser tier
            needs the command line.
          </span>
          <q-input v-if="form.safety === 'autonomous'" v-model="form.confirm" outlined dense
            label="Type autonomous to confirm that nothing will be asked" data-testid="confirm-autonomous" />
        </div>
        <div class="field">
          <span id="policy-label" class="label">Content policy</span>
          <div class="choices" role="radiogroup" aria-labelledby="policy-label">
            <div v-for="policy in options.content_policies" :key="policy.value" class="choice"
              :class="{ off: policy.phase }" data-testid="policy-option" :data-value="policy.value">
              <q-radio v-model="form.content_policy" :val="policy.value" :label="policy.label"
                :disable="!!policy.phase" dense />
              <small v-if="policy.phase">arrives in Phase {{ policy.phase }}</small>
            </div>
          </div>
          <div v-if="form.content_policy === 'custom'" class="hint" data-testid="custom-policy">
            <template v-if="options.custom_policy.error">
              <span role="alert" data-testid="custom-policy-error">{{ options.custom_policy.error }}</span>
            </template>
            <template v-else>
              These rules from <span class="mono">{{ options.custom_policy.file }}</span> are added to the system
              prompt as they are written, and nothing else is added:
              <ul style="margin: 0.3rem 0 0; padding-left: 1.2rem">
                <li v-for="rule in options.custom_policy.rules" :key="rule" data-testid="custom-rule">{{ rule }}</li>
              </ul>
              <span v-if="!options.custom_policy.rules.length">(the file lists no rule)</span>
            </template>
          </div>
        </div>
        <div class="field">
          <span id="meta-label" class="label">Metacognition</span>
          <div class="hint">
            Server level: <b data-testid="metacognition-level">{{ options.metacognition }}</b>.
            It sets the switches below to start with; change any of them for this run.
          </div>
          <div class="meta-features" role="group" aria-labelledby="meta-label">
            <template v-for="group in featureGroups" :key="group.id">
              <div class="meta-group" :data-testid="`meta-group-${group.id}`">{{ group.title }}</div>
              <div v-for="feature in group.items" :key="feature.id" class="meta-feature"
                :class="{ off: !usable(feature) }" data-testid="meta-feature" :data-value="feature.id">
                <q-toggle v-model="features[feature.id]" :label="feature.label" :disable="!usable(feature)"
                  dense :data-testid="`meta-${feature.id}`" />
                <small class="muted">
                  {{ feature.description }}
                  <span v-if="!feature.available" data-testid="meta-unavailable">
                    Not available: this server was started with
                    <span class="mono">--metacognition off</span>, so its graph has no monitor.
                  </span>
                  <span v-else-if="missing(feature).length" data-testid="meta-needs">
                    Needs {{ missing(feature).map((f) => f.label).join(' and ') }} switched on.
                  </span>
                  <span class="meta-source mono" data-testid="meta-source"
                    :title="`Defined in ${feature.source.spec}; implemented in ${feature.source.code.join(', ')}`">
                    {{ feature.source.spec }} · {{ feature.source.code.join(', ') }}
                  </span>
                  <span v-if="feature.research.length" class="meta-research" data-testid="meta-research">
                    Related research:
                    <template v-for="(paper, index) in feature.research" :key="paper.url">
                      <template v-if="index">; </template>
                      <a :href="paper.url" target="_blank" rel="noopener noreferrer"
                        :title="`${paper.title} (${paper.authors}, ${paper.year})`">{{ paper.authors }} {{ paper.year }}</a>
                    </template>
                  </span>
                </small>
              </div>
            </template>
          </div>
        </div>
        <div v-if="options.later.length" class="field">
          <span class="label">Later options</span>
          <div class="choices">
            <q-chip v-for="item in options.later" :key="item.name" outline square disable
              data-testid="later-option">
              {{ item.name }}&nbsp;<small>arrives in Phase {{ item.phase }}</small>
            </q-chip>
          </div>
        </div>
        <div v-if="blocked" class="approval" style="margin: 0" role="alert" data-testid="start-blocked">
          <b>A run cannot start yet.</b>
          <div v-for="row in failing" :key="row.id" style="margin-top: 0.4rem" data-testid="blocked-row">
            {{ row.name }}: {{ row.detail }}. <span class="muted">{{ row.fix }}</span>
          </div>
          <p style="margin-bottom: 0"><RouterLink to="/health">Open the Health page</RouterLink></p>
        </div>
        <p v-if="error" class="state error" style="padding: 0" role="alert" data-testid="start-error">{{ error }}</p>
        <div>
          <q-btn type="submit" color="primary" unelevated no-caps icon="play_arrow" label="Start run"
            :disable="!canStart" data-testid="start-run" />
        </div>
      </form>
    </div>
  </div>
</template>
