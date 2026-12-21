<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import { api, statusLabel, type Cost } from '../api'

// Two threads side by side: a fork and its parent, or two forks of one checkpoint.
interface Side {
  thread_id: string
  task: string | null
  mode: string
  status: string
  mix: string | null
  parent: string | null
  parent_checkpoint: string | null
  result: string | null
  error: string | null
  steps: number
  cost: Cost
  cost_text: string
  models: string[]
  refusals: { calls: number; soft: number; hard: number; set_aside: number }
}

const route = useRoute()
const sides = ref<Side[]>([])
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')
const a = computed(() => (typeof route.query.a === 'string' ? route.query.a : ''))
const b = computed(() => (typeof route.query.b === 'string' ? route.query.b : ''))

async function load(): Promise<void> {
  if (!a.value || !b.value) {
    error.value = 'Two threads are needed. Open a thread\'s Checkpoints tab and choose one to compare with.'
    state.value = 'error'
    return
  }
  state.value = 'loading'
  try {
    const data = await api<{ a: Side; b: Side }>(
      `/api/compare?a=${encodeURIComponent(a.value)}&b=${encodeURIComponent(b.value)}`)
    sides.value = [data.a, data.b]
    state.value = 'ready'
  } catch (cause) {
    error.value = (cause as Error).message
    state.value = 'error'
  }
}
function relation(side: Side): string {
  const other = sides.value.find((s) => s.thread_id !== side.thread_id)
  if (side.parent && other && side.parent === other.thread_id) return `forked from ${other.thread_id}`
  if (side.parent && other && side.parent === other.parent) return `fork of ${side.parent}`
  return side.parent ? `fork of ${side.parent}` : 'original thread'
}
watch([a, b], load)
onMounted(load)
</script>

<template>
  <div class="page" data-testid="compare-page">
    <div class="inner wide">
      <h1>Compare</h1>
      <div v-if="state === 'loading'" class="state" data-testid="compare-loading">Loading the two threads…</div>
      <div v-else-if="state === 'error'" class="state error" data-testid="compare-error">
        <p>{{ error }}</p>
        <q-btn v-if="a && b" outline no-caps dense label="Retry" @click="load" />
      </div>
      <template v-else>
        <p class="muted">
          What each thread produced, what it cost and how often its models refused. Each thread's figures are its
          own: a fork counts from the fork.
        </p>
        <div class="compare">
          <section v-for="side in sides" :key="side.thread_id" class="card" data-testid="compare-side"
            :data-thread="side.thread_id">
            <h2 style="margin-bottom: 0.2rem">
              <RouterLink :to="`/threads/${side.thread_id}`" class="mono">{{ side.thread_id }}</RouterLink>
            </h2>
            <div class="muted" data-testid="compare-relation">{{ relation(side) }}</div>
            <dl class="facts">
              <dt>Mix</dt><dd data-testid="compare-mix">{{ side.mix ?? '.env endpoint' }}</dd>
              <dt>Models used</dt>
              <dd data-testid="compare-models">{{ side.models.join(', ') || 'none yet' }}</dd>
              <dt>Status</dt><dd data-testid="compare-status">{{ statusLabel(side.status) }}</dd>
              <dt>Cost</dt>
              <dd><b data-testid="compare-cost">{{ side.cost_text }}</b>
                <span class="muted"> · {{ side.cost.tokens_in }} in / {{ side.cost.tokens_out }} out</span></dd>
              <dt>Refusals</dt>
              <dd data-testid="compare-refusals" :data-soft="side.refusals.soft" :data-hard="side.refusals.hard">
                {{ side.refusals.hard }} hard, {{ side.refusals.soft }} soft in {{ side.refusals.calls }} model call(s)
                <span v-if="side.refusals.set_aside" class="muted"> · {{ side.refusals.set_aside }} reply(ies) set aside</span>
              </dd>
            </dl>
            <div class="subhead">Output</div>
            <!-- Model output: shown as text, never as markup. -->
            <pre v-if="side.result" class="text" data-testid="compare-output">{{ side.result }}</pre>
            <p v-else class="muted" data-testid="compare-no-output">
              {{ side.error ? `Failed: ${side.error}` : 'No output yet: the run has not finished.' }}
            </p>
          </section>
        </div>
      </template>
    </div>
  </div>
</template>
