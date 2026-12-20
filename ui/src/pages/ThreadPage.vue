<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import ApprovalPanel from '../components/ApprovalPanel.vue'
import GraphView from '../components/GraphView.vue'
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

const tab = computed(() => (route.query.tab === 'graph' ? 'graph' : 'timeline'))
const graphMounted = ref(tab.value === 'graph')
function show(name: string): void {
  if (name === 'graph') graphMounted.value = true
  void router.replace({ query: name === 'timeline' ? {} : { tab: name } })
}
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
        </div>
      </div>
      <div class="tabbar">
        <q-tabs :model-value="tab" dense no-caps align="left" active-color="primary" indicator-color="primary"
          @update:model-value="show">
          <q-tab name="timeline" label="Timeline" data-testid="tab-timeline" />
          <q-tab name="graph" label="Graph" data-testid="tab-graph" />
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
        <GraphView v-if="graphMounted" v-show="tab === 'graph'" :active="view.activeNode" :visited="visited" />
      </div>
    </section>
    <Inspector v-if="store.inspectorOpen" :handle="handle" />
  </template>
</template>
