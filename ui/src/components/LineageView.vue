<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { Handle, Position, VueFlow, type Edge, type Node } from '@vue-flow/core'
import '@vue-flow/core/dist/style.css'
import '@vue-flow/core/dist/theme-default.css'
import { api, statusLabel, type Cost } from '../api'
import type { ThreadView } from '../thread'

// Threads linked through briefs: a research run whose brief a writing or
// coding run started from. A brief is untrusted, and the edge says so.
const props = defineProps<{ view: ThreadView }>()
const router = useRouter()
interface Row {
  thread_id: string; task: string | null; mode: string; status: string; cost_text: string; tainted: boolean
  current: boolean; style: string | null; has_brief: boolean
}
interface Link { from: string; to: string; kind: string; untrusted: boolean }
interface Lineage { threads: Row[]; edges: Link[]; cost: Cost; cost_text: string }
const lineage = ref<Lineage | null>(null)
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')

async function load(): Promise<void> {
  try {
    lineage.value = await api<Lineage>(`/api/threads/${props.view.id}/lineage`)
    state.value = 'ready'
  } catch (cause) {
    error.value = (cause as Error).message
    state.value = 'error'
  }
}
const marks = computed(() => props.view.events.filter((e) => e.type === 'run_end' || e.type === 'handoff').length)
watch(marks, load)
onMounted(load)

// Columns by distance from a thread that took in no brief.
const depth = computed(() => {
  const found: Record<string, number> = {}
  const edges = lineage.value?.edges ?? []
  const of = (id: string, seen: string[] = []): number => {
    if (found[id] !== undefined) return found[id]
    const parents = edges.filter((e) => e.to === id && !seen.includes(e.from))
    return (found[id] = parents.length ? 1 + Math.max(...parents.map((e) => of(e.from, [...seen, id]))) : 0)
  }
  for (const row of lineage.value?.threads ?? []) of(row.thread_id)
  return found
})
const nodes = computed<Node[]>(() => {
  const used: Record<number, number> = {}
  return (lineage.value?.threads ?? []).map((row) => {
    const column = depth.value[row.thread_id] ?? 0
    const line = (used[column] = (used[column] ?? -1) + 1)
    return {
      id: row.thread_id, type: 'thread', position: { x: column * 440, y: line * 150 }, data: row,
      ariaLabel: `${row.mode} thread ${row.thread_id}: ${row.task ?? ''}`,
    }
  })
})
const edges = computed<Edge[]>(() =>
  (lineage.value?.edges ?? []).map((link) => ({
    id: `${link.from}-${link.to}`, source: link.from, target: link.to, label: 'brief · untrusted',
    class: 'untrusted-edge', labelBgPadding: [6, 3] as [number, number], labelBgBorderRadius: 4,
    ariaLabel: `Brief from ${link.from} to ${link.to}, untrusted`,
  })))
</script>

<template>
  <div class="fanout-wrap" data-testid="lineage">
    <div v-if="state === 'loading'" class="state" data-testid="lineage-loading">Loading the lineage…</div>
    <div v-else-if="state === 'error'" class="state error" data-testid="lineage-error">
      <p>The lineage could not be loaded: {{ error }}</p>
      <q-btn outline no-caps dense label="Retry" @click="load" />
    </div>
    <template v-else-if="lineage">
      <p class="muted fanout-summary" data-testid="lineage-summary">
        <template v-if="lineage.edges.length">
          {{ lineage.threads.length }} threads linked through briefs · combined cost
          <b data-testid="lineage-cost">{{ lineage.cost_text }}</b>
          ({{ lineage.cost.tokens_in }} tokens in, {{ lineage.cost.tokens_out }} out)
        </template>
        <template v-else>
          This thread is not linked to another one. A link appears when a run is started from this thread's brief
          (New run → Source thread, or <span class="mono">--from-thread</span>).
        </template>
      </p>
      <!-- The same links as a list, for a screen reader and for tests. -->
      <ul class="sr-only" data-testid="lineage-edges">
        <li v-for="link in lineage.edges" :key="link.from + link.to" data-testid="lineage-edge" :data-from="link.from"
          :data-to="link.to" :data-untrusted="link.untrusted">
          brief from {{ link.from }} to {{ link.to }}: untrusted
        </li>
      </ul>
      <div class="fanout">
        <VueFlow :key="lineage.threads.length + '-' + lineage.edges.length" :nodes="nodes" :edges="edges"
          :nodes-draggable="false" :nodes-connectable="false" :zoom-on-scroll="false" :prevent-scrolling="false"
          :min-zoom="0.3" :max-zoom="1" fit-view-on-init>
          <template #node-thread="{ data }">
            <Handle type="target" :position="Position.Left" />
            <div class="fan-branch" :class="{ done: data.current }" role="button" tabindex="0"
              data-testid="lineage-node" :data-id="data.thread_id" :data-mode="data.mode" :data-current="data.current"
              @click="router.push(`/threads/${data.thread_id}`)"
              @keydown.enter="router.push(`/threads/${data.thread_id}`)">
              <div class="fan-head">
                <span><b>{{ data.mode }}</b> <span class="mono">{{ data.thread_id }}</span></span>
                <span class="fan-status">{{ statusLabel(data.status) }}</span>
              </div>
              <div class="fan-question">{{ data.task }}</div>
              <div class="fan-foot">
                <span data-testid="lineage-node-cost">{{ data.cost_text }}</span>
                <q-badge v-if="data.tainted" color="orange-9" data-testid="lineage-tainted">tainted</q-badge>
                <span v-if="data.current" class="muted"> · this thread</span>
              </div>
            </div>
            <Handle type="source" :position="Position.Right" />
          </template>
        </VueFlow>
      </div>
    </template>
  </div>
</template>
