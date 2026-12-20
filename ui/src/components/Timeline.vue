<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import { formatCallCost, reasonText, type AgentEvent } from '../api'
import type { ThreadView } from '../thread'

const props = defineProps<{ view: ThreadView }>()
const box = ref<HTMLElement | null>(null)
const following = ref(true)

// Everything shown here is plain text: model output and tool content are
// untrusted and are never rendered as HTML.
function title(event: AgentEvent): string {
  const d = event.data
  switch (event.type) {
    case 'run_start':
      return d.resumed ? 'Run resumed' : `Run started (${d.mode}, safety ${d.safety})`
    case 'node':
      return d.name
    case 'model_call':
      return `${d.role} · ${d.model}`
    case 'tool_call':
      return d.tool
    case 'tool_result':
      return d.summary ?? `${d.tool} returned ${d.chars} characters`
    case 'approval_request':
      return `Approval needed: ${d.tool}`
    case 'approval_decision':
      return `${d.tool}: ${d.decision}`
    case 'taint':
      return `Untrusted content entered: ${d.kind} ${d.ref}`
    case 'snapshot':
      return `Workspace snapshot ${String(d.sha).slice(0, 8)}`
    case 'control':
      return d.detail ? `${d.action}: ${d.detail}` : d.action
    case 'run_end':
      return `Run ended: ${d.status}`
    case 'rewind':
      return 'Rewound'
    case 'fork':
      return 'Forked'
    default:
      return event.type
  }
}
function sub(event: AgentEvent): string {
  const d = event.data
  if (event.type === 'model_call') return `${d.tokens_in} in / ${d.tokens_out} out · ${formatCallCost(d)}`
  if (event.type === 'approval_request') return reasonText(d.reasons)
  if (event.type === 'run_end' && d.error) return d.error
  return ''
}
function body(event: AgentEvent): string {
  const d = event.data
  if (event.type === 'model_call') return d.text ?? ''
  if (event.type === 'tool_call') return JSON.stringify(d.args, null, 2)
  if (event.type === 'tool_result' && !d.summary) return d.preview ?? ''
  return ''
}
const LABELS: Record<string, string> = {
  run_start: 'run', run_end: 'run', node: 'node', model_call: 'model', tool_call: 'tool', tool_result: 'result',
  approval_request: 'approval', approval_decision: 'approval', taint: 'taint', snapshot: 'snapshot',
  control: 'control', rewind: 'rewind', fork: 'fork',
}
const liveText = computed(() => (props.view.liveCall ? props.view.live[props.view.liveCall] ?? '' : null))

function onScroll(): void {
  const el = box.value
  following.value = !el || el.scrollHeight - el.scrollTop - el.clientHeight < 40
}
function jump(): void {
  following.value = true
  const el = box.value
  if (el) el.scrollTop = el.scrollHeight
}
// New events never move the view while the user is reading earlier ones.
watch(
  () => [props.view.events.length, liveText.value],
  async () => {
    if (!following.value) return
    await nextTick()
    const el = box.value
    if (el) el.scrollTop = el.scrollHeight
  },
)
onMounted(jump)
</script>

<template>
  <div class="tl-wrap">
  <div ref="box" class="timeline" data-testid="timeline" @scroll="onScroll">
    <div v-if="!view.events.length && liveText === null" class="state" data-testid="timeline-empty">
      {{ view.connected ? 'No events yet.' : 'Connecting to the event stream…' }}
    </div>
    <div v-for="event in view.events" :key="event.id" class="ev" :class="event.type"
      data-testid="event" :data-type="event.type" :data-id="event.id">
      <div class="kind">{{ LABELS[event.type] ?? event.type }}</div>
      <div class="body">
        <div>{{ title(event) }}</div>
        <div v-if="sub(event)" class="sub">{{ sub(event) }}</div>
        <pre v-if="body(event)" class="text" data-testid="event-text">{{ body(event) }}</pre>
      </div>
    </div>
    <div v-if="liveText !== null" class="ev live" data-testid="live-call">
      <div class="kind">model</div>
      <div class="body">
        <div>{{ view.liveRole }} · generating</div>
        <pre class="text" data-testid="live-text">{{ liveText }}<span class="caret" aria-hidden="true" /></pre>
      </div>
    </div>
  </div>
  <q-btn v-if="!following" class="jump" color="primary" unelevated rounded no-caps dense padding="xs md"
    icon="arrow_downward" label="Jump to latest" data-testid="jump-latest" @click="jump" />
  </div>
</template>
