<script setup lang="ts">
import { onMounted, reactive, ref } from 'vue'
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

const state = ref<'loading' | 'ready' | 'error'>('loading')
const loadError = ref('')
const form = reactive<Endpoint>({
  base_url: '', model: '', context_window: 0, price_in: null, price_out: null, is_local: true, key_present: false,
})
const saved = ref('')
const saveError = ref('')
const testing = ref(false)
const probe = ref<{ completion: Probe; tool_call: Probe } | null>(null)
const probeError = ref('')

async function load(): Promise<void> {
  state.value = 'loading'
  try {
    Object.assign(form, await api<Endpoint>('/api/settings'))
    state.value = 'ready'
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
  } catch (cause) {
    saveError.value = (cause as Error).message
  }
}

async function test(): Promise<void> {
  testing.value = true
  probe.value = null
  probeError.value = ''
  try {
    probe.value = await api('/api/settings/test', 'POST', {})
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
          <q-btn outline no-caps label="Test endpoint" :loading="testing" data-testid="settings-test" @click="test" />
          <span v-if="saved" class="muted" role="status" data-testid="settings-saved">{{ saved }}</span>
        </div>
        <p v-if="saveError" class="state error" style="padding: 0" role="alert" data-testid="settings-save-error">
          {{ saveError }}
        </p>
        <p v-if="probeError" class="state error" style="padding: 0" role="alert">{{ probeError }}</p>
        <div v-if="probe" class="hrows" data-testid="probe-result">
          <div class="hrow" data-testid="probe-completion" :data-ok="probe.completion.ok">
            <span :class="probe.completion.ok ? 'ok' : 'bad'" aria-hidden="true">{{ probe.completion.ok ? '✓' : '✕' }}</span>
            <b>Completion</b><div>{{ probe.completion.detail }}</div>
          </div>
          <div class="hrow" data-testid="probe-tool" :data-ok="probe.tool_call.ok">
            <span :class="probe.tool_call.ok ? 'ok' : 'bad'" aria-hidden="true">{{ probe.tool_call.ok ? '✓' : '✕' }}</span>
            <b>Tool call</b><div>{{ probe.tool_call.detail }}</div>
          </div>
        </div>
      </form>
    </div>
  </div>
</template>
