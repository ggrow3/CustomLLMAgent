<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { RouterLink } from 'vue-router'
import { Handle, MarkerType, Position, VueFlow, type Edge, type Node, type VueFlowStore } from '@vue-flow/core'
import '@vue-flow/core/dist/style.css'
import '@vue-flow/core/dist/theme-default.css'
import { api, formatTook, type Paper, type PathStep } from '../api'

// The graph comes from the compiled graph (get_graph()). Mermaid works out where the nodes go;
// they are then drawn as elements that can be dragged, and the run is traced on them. The
// layout is made once, and again only when the reader asks for the drawing with or without
// metacognition, or resets it.
const props = defineProps<{
  active: string | null
  paths: PathStep[][] // per prompt: the nodes entered, in order, with their events and how long each ran
  mode?: string
  features?: Record<string, boolean> // what this run has switched on
}>()
const emit = defineEmits<{ select: [node: string]; event: [id: number] }>()
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')

// What each metacognition feature adds to this graph, where it comes from, and how to switch it off.
interface GraphPart {
  id: string; label: string; default: boolean; available: boolean
  source: { spec: string; code: string[] }
  research: Paper[]
  nodes: string[] // nodes that exist for it
  inside: string[] // nodes it works inside
  note: string
  how_off: string
}
interface GraphMeta { level: string; shown: boolean; removable: boolean; removed: string[]; features: GraphPart[] }
interface GraphData {
  mermaid: string; nodes: string[]
  edges: { source: string; target: string; conditional: boolean }[]
  metacognition: GraphMeta
}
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

// --- layout: Mermaid's positions, then the reader's own ----------------------
const flow = shallowRef<VueFlowStore | null>(null) // the drawing that is on the page now
const NODE_W = 150
const NODE_H = 44
const nodes = shallowRef<Node[]>([])
const drawnEdges = ref<GraphData['edges']>([])
const layoutKey = ref(0)
const moved = ref(false) // the reader has dragged a node in this drawing
let computedLayout: Record<string, { x: number; y: number }> = {}
const storeKey = computed(() => `graph-layout:${props.mode ?? 'coding'}:${withMeta.value ? 'on' : 'off'}`)
const terminal = (name: string) => name.startsWith('__')

function positionsFrom(svg: string, names: string[]): Record<string, { x: number; y: number }> {
  // Mermaid's own output: each node is a group moved to its centre.
  const drawn = new DOMParser().parseFromString(svg, 'text/html')
  const found: Record<string, { x: number; y: number }> = {}
  names.forEach((name, index) => {
    const el = drawn.querySelector(`g.node[data-id="${name}"]`) ?? drawn.querySelector(`g.node[id^="flowchart-${name}-"]`)
    const at = /translate\(\s*(-?[\d.]+)[\s,]+(-?[\d.]+)/.exec(el?.getAttribute('transform') ?? '')
    found[name] = at
      ? { x: Math.round(Number(at[1]) * 1.3 - NODE_W / 2), y: Math.round(Number(at[2]) * 0.85 - NODE_H / 2) }
      : { x: 0, y: index * 90 } // not found in the drawing: still shown, in a column
  })
  return found
}
function saved(): Record<string, { x: number; y: number }> {
  try {
    return JSON.parse(localStorage.getItem(storeKey.value) ?? '{}') ?? {}
  } catch {
    return {}
  }
}
function place(): void {
  const mine = saved()
  moved.value = Object.keys(mine).length > 0
  nodes.value = Object.keys(computedLayout).map((name) => ({
    id: name, type: terminal(name) ? 'terminal' : 'step', position: mine[name] ?? computedLayout[name],
    data: { name, label: terminal(name) ? name.replace(/_/g, '') : name },
  }))
  layoutKey.value += 1
}
function dragged(moves: { node: Node }): void {
  const mine = saved()
  mine[moves.node.id] = { x: Math.round(moves.node.position.x), y: Math.round(moves.node.position.y) }
  localStorage.setItem(storeKey.value, JSON.stringify(mine))
  moved.value = true
}
function resetLayout(): void {
  localStorage.removeItem(storeKey.value)
  place()
}
// Called once the nodes have been measured, so the whole graph is in view from the start.
function fit(): void {
  void nextTick(() => flow.value?.fitView({ padding: 0.08 }))
}
function ready(instance: VueFlowStore): void {
  flow.value = instance
  fit()
}

let renders = 0
async function load(): Promise<void> {
  state.value = 'loading'
  try {
    const graph = await api<GraphData>(
      `/api/graph?mode=${props.mode ?? 'coding'}&metacognition=${withMeta.value ? 'on' : 'off'}`)
    const mermaid = (await import('mermaid')).default
    mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'neutral' })
    renders += 1
    // Rendered for its layout only. The picture itself is never put in the page.
    const { svg } = await mermaid.render(`graph-layout-${renders}`, graph.mermaid)
    window.__graphRenders = (window.__graphRenders ?? 0) + 1
    const names = [...new Set([...graph.edges.flatMap((e) => [e.source, e.target]), ...graph.nodes])]
    computedLayout = positionsFrom(svg, names)
    drawnEdges.value = graph.edges
    meta.value = graph.metacognition
    state.value = 'ready' // shown first: nodes are measured only in a box that has a size
    place()
  } catch (cause) {
    error.value = (cause as Error).message
    state.value = 'error'
  }
}

// --- the run on the graph ----------------------------------------------------
// A thread with follow-ups has one path per prompt. The latest is shown unless another is chosen.
const chosen = ref<number | null>(null)
const turnShown = computed(() => Math.min(chosen.value ?? props.paths.length, props.paths.length))
const latest = computed(() => turnShown.value === props.paths.length)
const path = computed(() => props.paths[turnShown.value - 1] ?? [])
function choose(event: Event): void {
  const turn = Number((event.target as HTMLSelectElement).value)
  endReplay()
  chosen.value = turn === props.paths.length ? null : turn
}
// While replaying, the path is shown up to one step; otherwise all of it.
const replayAt = ref<number | null>(null)
const playing = ref(false)
let timer: number | undefined
const STEP_MS = 600
const shown = computed(() => (replayAt.value === null ? path.value : path.value.slice(0, replayAt.value + 1)))
// Nothing is running in an earlier prompt's path.
const current = computed(() =>
  replayAt.value === null ? (latest.value ? props.active : null) : path.value[replayAt.value]?.name ?? null)
const order = computed(() => {
  const first: Record<string, number> = {}
  for (const step of shown.value) first[step.name] ??= Object.keys(first).length + 1
  return first
})
const times = computed(() => {
  const count: Record<string, number> = {}
  for (const step of shown.value) count[step.name] = (count[step.name] ?? 0) + 1
  return count
})
// How long each node has run in the path shown. A step still running counts up to now.
const now = ref(Date.now())
let clock: number | undefined
const stepMs = (step: PathStep) => step.ms ?? Math.max(0, now.value - step.since * 1000)
const spent = computed(() => {
  const sum: Record<string, number> = {}
  for (const step of shown.value) sum[step.name] = (sum[step.name] ?? 0) + stepMs(step)
  return sum
})
const total = computed(() => path.value.reduce((sum, step) => sum + stepMs(step), 0))
const taken = computed(() => {
  const count: Record<string, number> = {}
  let from = '__start__'
  for (const step of shown.value) {
    const key = `${from}->${step.name}`
    count[key] = (count[key] ?? 0) + 1
    from = step.name
  }
  return count
})
// The edge the run came in by, to the node that is running (or lit by the replay).
const entering = computed(() => {
  const last = shown.value.length - 1
  if (!current.value || last < 0 || shown.value[last].name !== current.value) return ''
  return `${last ? shown.value[last - 1].name : '__start__'}->${current.value}`
})
const edges = computed<Edge[]>(() => drawnEdges.value.map((edge) => {
  const id = `${edge.source}->${edge.target}`
  const count = taken.value[id] ?? 0
  return {
    id, source: edge.source, target: edge.target, markerEnd: MarkerType.ArrowClosed,
    animated: id === entering.value,
    label: count > 1 ? `${count} times` : undefined,
    class: [count ? 'taken' : 'not-taken', edge.conditional ? 'conditional' : ''].join(' '),
    ariaLabel: `${edge.source} to ${edge.target}${count ? `, taken ${count} time${count === 1 ? '' : 's'}` : ', not taken'}`,
  }
}))
function label(name: string): string {
  const parts = [`Show the timeline events of ${name}`]
  if (added.value.has(name)) parts.push('a metacognition node')
  if (name === current.value) parts.push('running now')
  else if (order.value[name]) parts.push(`reached ${times.value[name]} time${times.value[name] === 1 ? '' : 's'}`)
  if (order.value[name]) parts.push(`took ${formatTook(spent.value[name] ?? 0)}`)
  return parts.join(', ')
}

function stop(): void {
  window.clearInterval(timer)
  timer = undefined
  playing.value = false
}
function tick(): void {
  if (replayAt.value === null) return
  if (replayAt.value >= path.value.length - 1) {
    // The end of the path so far: back to the live view.
    stop()
    replayAt.value = null
    return
  }
  replayAt.value += 1
}
function replay(): void {
  if (!path.value.length) return
  stop()
  replayAt.value = 0
  playing.value = true
  timer = window.setInterval(tick, STEP_MS)
}
function pause(): void {
  if (playing.value) stop()
  else if (replayAt.value !== null) {
    playing.value = true
    timer = window.setInterval(tick, STEP_MS)
  }
}
function endReplay(): void {
  stop()
  replayAt.value = null
}

onMounted(() => {
  void load()
  clock = window.setInterval(() => (now.value = Date.now()), 1000)
})
onBeforeUnmount(() => {
  stop()
  window.clearInterval(clock)
})
watch(withMeta, load)
</script>

<template>
  <div class="graph" data-testid="graph">
    <div v-if="state === 'loading'" class="state" data-testid="graph-loading">Drawing the graph…</div>
    <div v-if="state === 'error'" class="state error" data-testid="graph-error">
      <p>The graph could not be drawn: {{ error }}</p>
      <q-btn outline no-caps dense label="Retry" @click="load" />
    </div>

    <template v-if="state === 'ready'">
      <div class="graph-bar">
        <nav class="trace" aria-label="The path the run has taken" data-testid="graph-trace">
          <span class="label">Path so far</span>
          <select v-if="paths.length > 1" class="trace-turn" aria-label="Which prompt's path to show"
            data-testid="trace-turn" :value="turnShown" @change="choose">
            <option v-for="n in paths.length" :key="n" :value="n">prompt {{ n }}</option>
          </select>
          <span v-if="path.length" class="muted trace-total" data-testid="trace-total">
            {{ path.length }} step{{ path.length === 1 ? '' : 's' }} · {{ formatTook(total) }}
          </span>
          <span v-if="!path.length" class="muted" data-testid="graph-trace-empty">The run has not entered a node yet.</span>
          <template v-for="(step, index) in path" :key="step.id">
            <span v-if="index" class="trace-arrow" aria-hidden="true">→</span>
            <button type="button" class="trace-step" data-testid="trace-step" :data-node="step.name"
              :class="{ lit: replayAt === index, ahead: replayAt !== null && index > replayAt,
                        running: latest && replayAt === null && index === path.length - 1 && active === step.name }"
              :title="`Open step ${index + 1} (${step.name}) in the timeline`" @click="emit('event', step.id)">
              <span data-testid="trace-name">{{ step.name }}</span>
              <span class="trace-time" data-testid="trace-time">{{ formatTook(stepMs(step)) }}</span>
            </button>
          </template>
        </nav>
        <div class="graph-tools">
          <span v-if="replayAt !== null" class="muted" data-testid="replay-step" aria-live="polite">
            step {{ replayAt + 1 }} of {{ path.length }}
          </span>
          <q-btn v-if="replayAt === null" outline no-caps dense icon="replay" label="Replay" :disable="!path.length"
            data-testid="replay" @click="replay" />
          <template v-else>
            <q-btn outline no-caps dense :icon="playing ? 'pause' : 'play_arrow'" :label="playing ? 'Pause' : 'Continue'"
              data-testid="replay-pause" @click="pause" />
            <q-btn flat no-caps dense label="Stop" data-testid="replay-stop" @click="endReplay" />
          </template>
          <q-btn outline dense icon="zoom_out" aria-label="Zoom out" data-testid="graph-zoom-out"
            @click="flow?.zoomOut()" />
          <q-btn outline dense icon="zoom_in" aria-label="Zoom in" data-testid="graph-zoom-in"
            @click="flow?.zoomIn()" />
          <q-btn outline no-caps dense icon="fit_screen" label="Fit" data-testid="graph-fit" @click="fit" />
          <q-btn outline no-caps dense icon="restart_alt" label="Reset layout" :disable="!moved"
            data-testid="graph-reset" @click="resetLayout" />
        </div>
      </div>
      <p class="muted graph-hint">
        Drag a node to move it; the layout is remembered. Click a node to see its events.
        A solid line is a path the run took; a faint one it did not. Times are how long each step ran,
        not counting time spent waiting for you.
      </p>
    </template>

    <div v-show="state === 'ready'" class="graph-flow" data-testid="graph-svg"
      :data-metacognition="withMeta ? 'on' : 'off'" :data-replaying="replayAt !== null">
      <VueFlow v-if="state === 'ready'" :key="layoutKey" :nodes="nodes" :edges="edges" :nodes-connectable="false"
        :elements-selectable="false" :zoom-on-scroll="false" :prevent-scrolling="false" :min-zoom="0.3"
        :max-zoom="1.5" @pane-ready="ready" @nodes-initialized="fit" @node-drag-stop="dragged">
        <template #node-step="{ data }">
          <Handle type="target" :position="Position.Top" />
          <div class="gnode node" role="button" tabindex="0" data-testid="graph-node" :data-node="data.name"
            :class="{ active: current === data.name, visited: !!order[data.name], 'meta-added': added.has(data.name) }"
            :aria-label="label(data.name)" @click="emit('select', data.name)"
            @keydown.enter="emit('select', data.name)">
            <span v-if="order[data.name]" class="gnode-order" data-testid="graph-node-order"
              :title="`Reached ${order[data.name]}${['st', 'nd', 'rd'][order[data.name] - 1] ?? 'th'}`">
              {{ order[data.name] }}
            </span>
            <span class="gnode-label">{{ data.label }}</span>
            <small v-if="current === data.name" class="gnode-state" data-testid="graph-node-running">
              {{ replayAt === null ? 'running' : 'here' }}
            </small>
            <small v-else-if="(times[data.name] ?? 0) > 1" class="gnode-state" data-testid="graph-node-times">
              ran {{ times[data.name] }} times
            </small>
            <small v-if="order[data.name]" class="gnode-time" data-testid="graph-node-time"
              :title="`Time this node has run${(times[data.name] ?? 0) > 1 ? ', all visits together' : ''}`">
              {{ formatTook(spent[data.name] ?? 0) }}
            </small>
          </div>
          <Handle type="source" :position="Position.Bottom" />
        </template>
        <template #node-terminal="{ data }">
          <Handle type="target" :position="Position.Top" />
          <div class="gterminal" data-testid="graph-terminal" :data-node="data.name">{{ data.label }}</div>
          <Handle type="source" :position="Position.Bottom" />
        </template>
      </VueFlow>
    </div>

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
          <span role="cell">
            <span class="mono graph-meta-source" data-testid="graph-meta-source">
              {{ part.source.spec }}<br>{{ part.source.code.join(', ') }}
            </span>
            <span class="papers" data-testid="graph-meta-research">
              <span class="papers-title">Related research</span>
              <span v-if="!part.research.length" class="muted">None: this one is bookkeeping, not a studied idea.</span>
              <span v-for="paper in part.research" :key="paper.url" class="paper">
                <a :href="paper.url" target="_blank" rel="noopener noreferrer" data-testid="paper-link">{{ paper.title }}</a>
                <span class="muted"> {{ paper.authors }}, {{ paper.year }}</span>
              </span>
            </span>
          </span>
          <span role="cell" data-testid="graph-meta-off">{{ part.how_off }}</span>
        </div>
      </div>
      <p class="muted">
        A run keeps the switches it started with. To run without one, start a
        <RouterLink to="/new">new run</RouterLink> with it switched off. The research listed is the published
        work each idea is closest to; links open the paper's own page.
      </p>
    </section>
  </div>
</template>
