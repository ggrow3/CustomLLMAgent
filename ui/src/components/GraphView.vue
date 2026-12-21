<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import { api } from '../api'

// The graph comes from the compiled graph (get_graph()) and is rendered
// once. The active node is shown by toggling classes on the rendered nodes.
const props = defineProps<{ active: string | null; visited: string[]; mode?: string }>()
const emit = defineEmits<{ select: [node: string] }>()
const host = ref<HTMLElement | null>(null)
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')
let nodes: string[] = []

declare global {
  interface Window { __graphRenders?: number }
}

function highlight(): void {
  for (const name of nodes) {
    // Mermaid 13 names a node with data-id; earlier versions used the element id.
    const el =
      host.value?.querySelector(`g.node[data-id="${name}"]`) ??
      host.value?.querySelector(`g.node[id^="flowchart-${name}-"]`)
    if (!el) continue
    el.classList.toggle('active', name === props.active)
    el.classList.toggle('visited', props.visited.includes(name))
    el.setAttribute('data-node', name)
    if (!el.hasAttribute('tabindex')) {
      // A node is a control: it filters the timeline to its events.
      el.setAttribute('tabindex', '0')
      el.setAttribute('role', 'button')
      el.setAttribute('aria-label', `Show the timeline events of ${name}`)
      el.addEventListener('click', () => emit('select', name))
      el.addEventListener('keydown', (event) => {
        if ((event as KeyboardEvent).key === 'Enter') emit('select', name)
      })
    }
  }
}

async function load(): Promise<void> {
  state.value = 'loading'
  try {
    const graph = await api<{ mermaid: string; nodes: string[] }>(`/api/graph?mode=${props.mode ?? 'coding'}`)
    const mermaid = (await import('mermaid')).default
    mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'neutral' })
    const { svg } = await mermaid.render('coding-graph', graph.mermaid)
    window.__graphRenders = (window.__graphRenders ?? 0) + 1
    nodes = graph.nodes
    state.value = 'ready'
    // Mermaid's own output, produced under securityLevel 'strict'.
    host.value!.innerHTML = svg
    highlight()
  } catch (cause) {
    error.value = (cause as Error).message
    state.value = 'error'
  }
}

onMounted(load)
watch(() => [props.active, props.visited.length], highlight)
</script>

<template>
  <div class="graph" data-testid="graph">
    <div v-if="state === 'loading'" class="state" data-testid="graph-loading">Drawing the graph…</div>
    <div v-if="state === 'error'" class="state error" data-testid="graph-error">
      <p>The graph could not be drawn: {{ error }}</p>
      <q-btn outline no-caps dense label="Retry" @click="load" />
    </div>
    <div v-show="state === 'ready'" ref="host" data-testid="graph-svg" />
  </div>
</template>
