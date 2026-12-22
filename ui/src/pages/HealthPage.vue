<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { api } from '../api'
import { store } from '../store'

interface Row { id: string; name: string; ok: boolean; detail: string; fix: string }
const rows = ref<Row[]>([])
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')

async function load(): Promise<void> {
  state.value = 'loading'
  try {
    rows.value = (await api<{ rows: Row[] }>('/api/health')).rows
    state.value = 'ready'
  } catch (cause) {
    error.value = (cause as Error).message
    state.value = 'error'
  }
}

// Start Docker Desktop from here (local mode). The engine takes a while to come
// up, so the rows are checked again, quietly, until Docker answers or time is up.
const starting = ref(false)
const dockerNote = ref('')
const dockerFailed = ref(false)
let timer: number | undefined

async function recheck(until: number): Promise<void> {
  try {
    rows.value = (await api<{ rows: Row[] }>('/api/health')).rows
  } catch {
    /* the next check may get through */
  }
  if (rows.value.find((row) => row.id === 'docker')?.ok) {
    starting.value = false
    dockerNote.value = 'Docker is running.'
    return
  }
  if (Date.now() > until) {
    starting.value = false
    dockerFailed.value = true
    dockerNote.value = 'Docker has not come up after two minutes. Open Docker Desktop to see why, then check again.'
    return
  }
  timer = window.setTimeout(() => void recheck(until), 3000)
}
async function startDocker(): Promise<void> {
  starting.value = true
  dockerFailed.value = false
  dockerNote.value = 'Asking Docker Desktop to start…'
  try {
    const answer = await api<{ started: boolean; detail: string }>('/api/health/docker/start', 'POST', {})
    dockerNote.value = answer.detail
    if (!answer.started) {
      // Already running, or it could not be started from here: show the rows as they are now.
      dockerFailed.value = !answer.detail.includes('already running')
      starting.value = false
      rows.value = (await api<{ rows: Row[] }>('/api/health')).rows
      return
    }
    await recheck(Date.now() + 120_000)
  } catch (cause) {
    starting.value = false
    dockerFailed.value = true
    dockerNote.value = (cause as Error).message
  }
}

onMounted(load)
onBeforeUnmount(() => window.clearTimeout(timer))
</script>

<template>
  <div class="page" data-testid="health-page">
    <div class="inner">
      <div class="line" style="justify-content: space-between">
        <h1>Health</h1>
        <q-btn outline no-caps dense padding="xs md" icon="refresh" label="Check again"
          :disable="state === 'loading'" data-testid="health-refresh" @click="load" />
      </div>
      <p class="muted">What a run depends on. A run cannot start while something it needs is failing.</p>
      <div v-if="state === 'loading'" class="state" data-testid="health-loading">Checking…</div>
      <div v-else-if="state === 'error'" class="state error" data-testid="health-error">
        <p>The checks could not be run: {{ error }}</p>
        <q-btn outline no-caps dense label="Retry" @click="load" />
      </div>
      <div v-else class="hrows">
        <div v-for="row in rows" :key="row.id" class="hrow" data-testid="health-row" :data-id="row.id"
          :data-ok="row.ok">
          <span :class="row.ok ? 'ok' : 'bad'" aria-hidden="true">{{ row.ok ? '✓' : '✕' }}</span>
          <b>{{ row.name }}</b>
          <div>
            <div><span class="sr-only">{{ row.ok ? 'Pass:' : 'Fail:' }}</span>{{ row.detail }}</div>
            <div v-if="row.fix" class="fix muted" data-testid="health-fix">Fix: {{ row.fix }}</div>
            <div v-if="row.id === 'docker' && store.deploy === 'local' && (!row.ok || dockerNote)" class="fix line">
              <q-btn v-if="!row.ok" outline no-caps dense padding="xs md" icon="play_arrow" label="Start Docker"
                :loading="starting" data-testid="docker-start" @click="startDocker" />
              <span v-if="dockerNote" :class="dockerFailed ? 'bad' : 'muted'" role="status"
                data-testid="docker-start-note">{{ dockerNote }}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
