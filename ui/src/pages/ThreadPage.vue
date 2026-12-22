<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import ApprovalPanel from '../components/ApprovalPanel.vue'
import CheckpointsTab from '../components/CheckpointsTab.vue'
import ContextBar from '../components/ContextBar.vue'
import ResultTab from '../components/ResultTab.vue'
import SandboxTab from '../components/SandboxTab.vue'
import FanOut from '../components/FanOut.vue'
import GraphView from '../components/GraphView.vue'
import ResearchResult from '../components/ResearchResult.vue'
import WritingResult from '../components/WritingResult.vue'
import LineageView from '../components/LineageView.vue'
import SourcesTab from '../components/SourcesTab.vue'
import Inspector from '../components/Inspector.vue'
import Timeline from '../components/Timeline.vue'
import { statusLabel } from '../api'
import { store } from '../store'
import { current, openThread } from '../thread'

const props = defineProps<{ id: string }>()
const route = useRoute()
const router = useRouter()
const handle = openThread(props.id)
current.value = handle
const view = handle.view
onBeforeUnmount(() => {
  handle.close()
  if (current.value === handle) current.value = null
})

const TABS = ['timeline', 'graph', 'sources', 'checkpoints', 'result', 'lineage', 'sandbox']
const research = computed(() => view.detail?.mode === 'research')
const writing = computed(() => view.detail?.mode === 'writing')
const tab = computed(() => {
  const name = typeof route.query.tab === 'string' ? route.query.tab : ''
  return TABS.includes(name) ? name : 'timeline'
})
const graphMounted = ref(tab.value === 'graph')
// The tab is part of the URL; the timeline's filters stay in it across tabs.
function show(name: string, extra: Record<string, string> = {}): void {
  if (name === 'graph') graphMounted.value = true
  const query: Record<string, any> = { ...route.query, ...extra, tab: name }
  if (name === 'timeline') delete query.tab
  void router.replace({ query })
}
// Clicking a graph node shows that node's events in the timeline.
function filterNode(name: string): void {
  show('timeline', { node: name })
}
// Clicking a research branch shows that branch's events.
function filterBranch(id: string): void {
  show('timeline', { q: `"branch":"${id}"` })
}
// One trace per run of the thread (a resume is a run of its own), opened in the local Phoenix.
const traces = computed(() => {
  const pattern = store.telemetry?.trace_url
  if (!pattern) return []
  return view.events
    .filter((e) => e.type === 'run_start' && e.data.trace_id)
    .map((e, index) => ({
      id: e.data.trace_id as string, run: index + 1, resumed: !!e.data.resumed,
      url: pattern.replace('{trace_id}', encodeURIComponent(e.data.trace_id)),
    }))
})
const visited = computed(() => view.events.filter((e) => e.type === 'node').map((e) => e.data.name as string))
</script>

<template>
  <div v-if="view.loading" class="state" data-testid="thread-loading">Loading the thread…</div>
  <div v-else-if="view.error && !view.detail" class="state error" data-testid="thread-error">
    <p>This thread could not be loaded: {{ view.error }}</p>
    <q-btn outline no-caps dense label="Retry" @click="handle.refresh" />
  </div>
  <template v-else-if="view.detail">
    <section class="runview">
      <div class="runhead">
        <div class="task" data-testid="thread-task">{{ view.detail.task }}</div>
        <div class="muted">
          <span class="mono">{{ view.id }}</span> · {{ view.detail.mode }} ·
          <span data-testid="run-status">{{ statusLabel(view.detail.status) }}</span>
          <span v-if="view.detail.error" data-testid="run-error"> · {{ view.detail.error }}</span>
          <span v-if="traces.length" data-testid="trace-links">
            · trace<template v-if="traces.length > 1">s</template>:
            <template v-for="(trace, index) in traces" :key="trace.id">
              <template v-if="index">, </template>
              <a :href="trace.url" target="_blank" rel="noopener" data-testid="trace-link" :data-trace="trace.id"
                :title="`Open the trace of ${trace.resumed ? 'this resumed run' : 'this run'} in Phoenix, on this machine`"
                >run {{ trace.run }}</a>
            </template>
          </span>
        </div>
        <ContextBar :events="view.events" />
      </div>
      <div class="tabbar">
        <q-tabs :model-value="tab" dense no-caps align="left" active-color="primary" indicator-color="primary"
          @update:model-value="show">
          <q-tab name="timeline" label="Timeline" data-testid="tab-timeline" />
          <q-tab name="graph" label="Graph" data-testid="tab-graph" />
          <q-tab v-if="research" name="sources" label="Sources" data-testid="tab-sources" />
          <q-tab name="checkpoints" label="Checkpoints" data-testid="tab-checkpoints" />
          <q-tab name="result" label="Result" data-testid="tab-result" />
          <q-tab name="lineage" label="Lineage" data-testid="tab-lineage" />
          <q-tab v-if="!research && !writing" name="sandbox" label="Sandbox" data-testid="tab-sandbox" />
        </q-tabs>
        <q-space />
        <q-btn flat no-caps dense padding="xs sm" :aria-expanded="store.inspectorOpen"
          :label="store.inspectorOpen ? 'Hide inspector' : 'Show inspector'" data-testid="inspector-toggle"
          @click="store.inspectorOpen = !store.inspectorOpen" />
      </div>
      <ApprovalPanel v-if="view.detail.pending.length" :handle="handle" />
      <div class="tabbody">
        <Timeline v-show="tab === 'timeline'" :view="view" />
        <!-- Kept mounted once opened, so the graph is rendered a single time. -->
        <!-- Research: the run as it fans out. Coding: the compiled graph. -->
        <FanOut v-if="research && graphMounted" v-show="tab === 'graph'" :view="view" @select="filterBranch"
          @node="filterNode" />
        <GraphView v-else-if="graphMounted" v-show="tab === 'graph'" :active="view.activeNode" :visited="visited"
          :mode="view.detail.mode" :features="view.detail.metacognition_features" @select="filterNode" />
        <SourcesTab v-if="research && tab === 'sources'" :view="view" />
        <CheckpointsTab v-if="tab === 'checkpoints'" :handle="handle" />
        <ResearchResult v-if="research && tab === 'result'" :view="view" />
        <WritingResult v-else-if="writing && tab === 'result'" :handle="handle" />
        <ResultTab v-else-if="tab === 'result'" :view="view" />
        <LineageView v-if="tab === 'lineage'" :view="view" />
        <SandboxTab v-if="!research && !writing && tab === 'sandbox'" :view="view" />
      </div>
    </section>
    <Inspector v-if="store.inspectorOpen" :handle="handle" />
  </template>
</template>
