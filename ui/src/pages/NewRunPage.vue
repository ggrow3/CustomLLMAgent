<script setup lang="ts">
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { RouterLink, useRouter } from 'vue-router'
import { api, ApiError } from '../api'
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
const form = reactive({ task: '', mode: 'coding', safety: 'safe', content_policy: 'open', confirm: '' })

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
}
const canStart = computed(
  () => !blocked.value && !starting.value && form.task.trim().length > 0 &&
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
    const result = await api<{ thread_id: string }>('/api/threads', 'POST', form)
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
        <div class="field">
          <span id="safety-label" class="label">Safety tier</span>
          <div class="choices" role="radiogroup" aria-labelledby="safety-label">
            <div v-for="tier in options.safety" :key="tier.value" class="choice" :class="{ off: !tier.allowed }"
              data-testid="safety-option" :data-value="tier.value">
              <q-radio v-model="form.safety" :val="tier.value" :label="tier.label" :disable="!tier.allowed" dense />
              <small>{{ TIER_HELP[tier.value] }}</small>
            </div>
          </div>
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
        </div>
        <div class="field">
          <span class="label">Metacognition</span>
          <div>
            <b data-testid="metacognition-level">{{ options.metacognition }}</b>
            <small class="muted">
              · {{ options.metacognition === 'off' ? 'no self-assessment and no monitor'
                : 'the model reports its confidence, and a monitor replans or asks you when the run is stuck' }}.
              Set when the server starts: <span class="mono">agent --ui --metacognition off|light</span>
            </small>
          </div>
        </div>
        <div class="field">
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
