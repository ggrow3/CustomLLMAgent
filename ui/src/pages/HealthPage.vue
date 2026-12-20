<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { api } from '../api'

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
onMounted(load)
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
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
