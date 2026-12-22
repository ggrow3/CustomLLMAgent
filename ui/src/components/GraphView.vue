<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { RouterLink } from 'vue-router'
import { api } from '../api'

// The graph comes from the compiled graph (get_graph()). It is rendered once, and again only
// when the reader asks for it with or without metacognition. The active node is shown by
// toggling classes on the rendered nodes.
const props = defineProps<{
  active: string | null; visited: string[]; mode?: string
  features?: Record<string, boolean> // what this run has switched on
}>()
const emit = defineEmits<{ select: [node: string] }>()
const host = ref<HTMLElement | null>(null)
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')
let nodes: string[] = []

// What each metacognition feature adds to this graph, where it comes from, and how to switch it off.
interface GraphPart {
  id: string; label: string; default: boolean; available: boolean
  source: { spec: string; code: string[] }
  nodes: string[] // nodes that exist for it
  inside: string[] // nodes it works inside
  note: string
  how_off: string
}
interface GraphMeta { level: string; shown: boolean; removable: boolean; removed: string[]; features: GraphPart[] }
const meta = ref<GraphMeta | null>(null)
const withMeta = ref(true)
const added = computed(() => new Set((meta.value?.features ?? []).flatMap((f) => f.nodes)))
function where(part: GraphPart): string {
  const said = [
    part.nodes.length ? `adds ${part.nodes.join(', ')}` : '',
    part.inside.length ? `works inside ${part.inside.join(', ')}` : '',
  ].filter(Boolean).join('; ')
  return said || 'nothing in this graph'
}
function onFor(part: GraphPart): boolean {
  return props.features ? !!props.features[part.id] : part.default
}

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
    // A node that exists for metacognition is drawn with a dashed outline.
    el.classList.toggle('meta-added', added.value.has(name))
    el.setAttribute('data-node', name)
    if (!el.hasAttribute('tabindex')) {
      // A node is a control: it filters the timeline to its events.
      el.setAttribute('tabindex', '0')
      el.setAttribute('role', 'button')
      el.setAttribute('aria-label', `Show the timeline events of ${name}`
        + (added.value.has(name) ? ' (a metacognition node)' : ''))
      el.addEventListener('click', () => emit('select', name))
      el.addEventListener('keydown', (event) => {
        if ((event as KeyboardEvent).key === 'Enter') emit('select', name)
      })
    }
  }
}

let renders = 0
async function load(): Promise<void> {
  state.value = 'loading'
  try {
    const graph = await api<{ mermaid: string; nodes: string[]; metacognition: GraphMeta }>(
      `/api/graph?mode=${props.mode ?? 'coding'}&metacognition=${withMeta.value ? 'on' : 'off'}`)
    const mermaid = (await import('mermaid')).default
    mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'neutral' })
    renders += 1
    const { svg } = await mermaid.render(`coding-graph-${renders}`, graph.mermaid)
    window.__graphRenders = (window.__graphRenders ?? 0) + 1
    nodes = graph.nodes
    meta.value = graph.metacognition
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
watch(withMeta, load)
</script>

<template>
  <div class="graph" data-testid="graph">
    <div v-if="state === 'loading'" class="state" data-testid="graph-loading">Drawing the graph…</div>
    <div v-if="state === 'error'" class="state error" data-testid="graph-error">
      <p>The graph could not be drawn: {{ error }}</p>
      <q-btn outline no-caps dense label="Retry" @click="load" />
    </div>
    <div v-show="state === 'ready'" ref="host" class="graph-drawing" data-testid="graph-svg"
      :data-metacognition="withMeta ? 'on' : 'off'" />
    <section v-if="meta && state !== 'error'" class="graph-meta" aria-labelledby="graph-meta-title"
      data-testid="graph-meta">
      <div class="graph-meta-head">
        <h2 id="graph-meta-title">Metacognition in this graph</h2>
        <q-toggle v-if="meta.removable" v-model="withMeta" dense label="Draw it with metacognition"
          data-testid="graph-meta-toggle" />
      </div>
      <p class="muted" data-testid="graph-meta-summary">
        <template v-if="!meta.removable">
          This server was started with <span class="mono">--metacognition off</span>: its graph has no Monitor,
          so there is nothing to take out.
        </template>
        <template v-else-if="meta.shown">
          Server level: <b>{{ meta.level }}</b>. A node with a dashed outline exists for metacognition. Switch
          the drawing off to see the graph without it.
        </template>
        <template v-else>
          Drawn as a server started with <span class="mono">--metacognition off</span> builds it.
          Taken out: <b data-testid="graph-meta-removed">{{ meta.removed.join(', ') || 'nothing' }}</b>.
          A run with every switch off takes this path.
        </template>
      </p>
      <div class="graph-meta-table" role="table" aria-label="What each metacognition feature adds">
        <div class="graph-meta-row head" role="row">
          <span role="columnheader">Feature</span><span role="columnheader">In the graph</span>
          <span role="columnheader">Where the idea comes from</span>
          <span role="columnheader">How to switch it off</span>
        </div>
        <div v-for="part in meta.features" :key="part.id" class="graph-meta-row" role="row"
          data-testid="graph-meta-feature" :data-value="part.id">
          <span role="cell">
            <b>{{ part.label }}</b>
            <small class="graph-meta-state" data-testid="graph-meta-state">
              <q-icon :name="onFor(part) ? 'toggle_on' : 'toggle_off'" size="18px" aria-hidden="true" />
              {{ onFor(part) ? 'on' : 'off' }} {{ features ? 'for this run' : 'by default' }}
            </small>
          </span>
          <span role="cell" data-testid="graph-meta-where">
            {{ where(part) }}
            <small v-if="part.note" class="muted">{{ part.note }}</small>
          </span>
          <span role="cell" class="mono graph-meta-source" data-testid="graph-meta-source">
            {{ part.source.spec }}<br>{{ part.source.code.join(', ') }}
          </span>
          <span role="cell" data-testid="graph-meta-off">{{ part.how_off }}</span>
        </div>
      </div>
      <p class="muted">
        A run keeps the switches it started with. To run without one, start a
        <RouterLink to="/new">new run</RouterLink> with it switched off.
      </p>
    </section>
  </div>
</template>
