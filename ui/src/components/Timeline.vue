<script setup lang="ts">
import { computed, nextTick, onMounted, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { backendText, formatCallCost, gateReason, sourceHow, type AgentEvent } from '../api'
import type { ThreadView } from '../thread'

const props = defineProps<{ view: ThreadView }>()
const route = useRoute()
const router = useRouter()
const box = ref<HTMLElement | null>(null)
const following = ref(true)
const collapsed = reactive(new Set<number>()) // ids of node events whose entries are hidden

// Everything shown here is plain text: model output and tool content are
// untrusted and are never rendered as HTML.
function title(event: AgentEvent): string {
  const d = event.data
  switch (event.type) {
    case 'run_start':
      return d.resumed ? 'Run resumed' : `Run started (${d.mode}, safety ${d.safety})`
    case 'node':
      return d.branch ? `${d.name} · ${d.branch}` : d.name
    case 'model_call':
      return d.branch ? `${d.role} ${d.branch} · ${d.model}` : `${d.role} · ${d.model}`
    case 'branch_start':
      return `Branch ${d.id} started`
    case 'branch_end':
      return `Branch ${d.id} ${d.status === 'done' ? 'finished' : 'ended: ' + String(d.status).replace(/_/g, ' ')}`
    case 'search':
      return `${d.engine ?? 'Web'} search: ${d.query}`
    case 'source':
      return d.ok ? `Read ${d.url}` : `Could not read ${d.url}`
    case 'verify':
      return `Citation check: ${d.verified} of ${d.total} claims found at their source`
    case 'round':
      return `Round ${d.round}: one more round for what is still open`
    case 'report':
      return `Report written: ${(d.files ?? []).join(', ')}`
    case 'recall':
      return `Recalled ${(d.memories ?? []).length} memory(ies) and ${(d.lessons ?? []).length} lesson(s)`
    case 'handoff':
      return `Brief taken in from thread ${d.from_thread}`
    case 'memory':
      return d.action === 'saved' ? `Memory saved: ${d.text}` : `Memory deleted: ${d.id}`
    case 'lesson':
      return d.rejected ? `Lesson rejected: ${d.text}` : `Lesson learned: ${d.text}`
    case 'outline':
      return `Outline: ${(d.points ?? []).length} point(s)`
    case 'draft':
      return `Draft ${d.file} ${d.author === 'user' ? 'saved from your edit' : 'written'}`
    case 'critique':
      return `Critique of v${d.of}: ${d.verdict === 'accept' ? 'accepted' : 'revision asked'}`
    case 'saved':
      return `Draft saved: ${d.file}`
    case 'model_error':
      return `${d.role} · ${d.model} failed`
    case 'tool_call':
      return d.tool
    case 'tool_result':
      return d.summary ?? `${d.tool} returned ${d.chars} characters`
    case 'approval_request':
      return `Approval needed: ${d.tool}`
    case 'approval_decision':
      return `${d.tool}: ${d.decision}`
    case 'monitor':
      return `Monitor: ${String(d.decision).replace('_', ' ')}`
    case 'ask_human':
      return d.refusal ? 'Refused, and no model is left to try' : 'Question for you'
    case 'human_answer':
      if (d.decision === 'accept') return 'You accepted the reply as it is'
      return d.decision === 'stop' ? 'You stopped the run' : `Your answer: ${d.answer}`
    case 'refusal':
      return `${d.verdict === 'hard' ? 'Hard' : 'Soft'} refusal · ${d.role} · ${d.model}`
    case 'reroute':
      return `Rerouted ${d.role}: ${d.from_model} → ${d.to_model}`
    case 'backoff':
      return `${d.model} answered ${d.status}: waiting ${d.wait}s`
    case 'rotation':
      return `Rotated ${d.role}: ${d.from_model} → ${d.to_model}`
    case 'escalation':
      return `Escalated ${d.role}: ${d.from_model} → ${d.to_model}`
    case 'compaction':
      return d.compacted
        ? `Summarised ${d.summarised_messages} older messages: ${d.tokens_before.toLocaleString()} → ${d.tokens_after.toLocaleString()} tokens`
        : `Older turns were not summarised: ${d.reason}`
    case 'blocked':
      return `Blocked by ${d.guard}: request to ${d.host}`
    case 'expectation':
      return d.phase === 'expect'
        ? `Expects of ${(d.tools ?? []).join(', ')}: ${d.expect ?? 'not stated'}`
        : `Outcome: ${d.outcome ?? 'not stated'}`
    case 'ledger':
      return d.why === 'plan' ? `Ledger opened: ${(d.entries ?? []).length} entry(ies)` : 'Ledger updated'
    case 'retrospective':
      return 'Retrospective written'
    case 'turn':
      return `Follow-up ${d.turn}: ${d.task}`
    case 'critic':
      return `Critic: ${d.verdict} · ${(d.calls ?? []).map((c: any) => c.tool).join(', ')}`
    case 'coverage':
      return d.action === 'added' ? 'Plan coverage: missing items added as steps' : 'Plan coverage: sent back to the planner'
    case 'taint':
      return `Untrusted content entered: ${d.kind} ${d.ref}`
    case 'snapshot':
      return `Workspace snapshot ${String(d.sha).slice(0, 8)}`
    case 'control':
      return d.detail ? `${d.action}: ${d.detail}` : d.action
    case 'run_end':
      return `Run ended: ${d.status}`
    case 'rewind':
      return `Rewound to checkpoint ${String(d.checkpoint_id).slice(0, 13)}`
    case 'fork':
      return `Forked from thread ${d.parent}` + (d.mix ? ` onto mix ${d.mix}` : '')
    default:
      return event.type
  }
}
function sub(event: AgentEvent): string {
  const d = event.data
  if (event.type === 'model_call') {
    // In failover mode the call says which backend answered; the price is that backend's.
    const backend = backendText(d)
    return `${d.tokens_in} in / ${d.tokens_out} out · ${formatCallCost(d)}${backend ? ' · ' + backend : ''}`
  }
  if (event.type === 'model_error') return d.error ?? ''
  if (event.type === 'approval_request') return gateReason(d.reasons, props.view.detail?.taint_sources?.[0])
  if (event.type === 'run_end' && d.error) return d.error
  if (event.type === 'ask_human') return d.question ?? ''
  if (event.type === 'refusal') {
    const kept = d.discarded ? 'reply set aside' : 'reply kept'
    return `${d.reason} · ${kept}`
  }
  if (event.type === 'reroute') {
    const why = d.trigger === 'soft_rate' ? 'soft refusal rate over the tolerance' : 'hard refusal'
    return `${why} · reroute ${d.reroutes} of ${d.max_reroutes}`
  }
  if (event.type === 'backoff') return `${d.role} · retry ${d.attempt} of ${d.retries}`
  if (event.type === 'rotation') return d.reason ?? ''
  if (event.type === 'escalation') {
    return `the step stalled · escalation ${d.escalations} of ${d.max_escalations} · mix ${d.mix}`
  }
  if (event.type === 'blocked') return `${d.role} · ${d.model} · the request was not sent`
  if (event.type === 'compaction') {
    const kept = d.compacted ? ` · ${d.facts} key facts kept, ${d.facts_restored} of them put back word for word` : ''
    return `${d.role} · ${d.model} · past 70% of ${Number(d.window).toLocaleString()} tokens${kept} · the first message is unchanged`
  }
  if (event.type === 'critic') return d.reason ?? ''
  if (event.type === 'coverage') return `left out: ${(d.missing ?? []).join('; ')}`
  if (event.type === 'branch_start') return d.question ?? ''
  if (event.type === 'branch_end') {
    const open = d.unanswered ? ` · open: ${d.unanswered}` : ''
    return `${d.claims} claim(s) · ${d.sources} source(s)${open}`
  }
  if (event.type === 'search') return `${d.branch} · ${d.results} result(s) · ${sourceHow(d.cache)}`
  if (event.type === 'source') {
    return `${d.branch} · ${sourceHow(d.cache)} · untrusted${d.ok ? '' : ' · ' + (d.error ?? 'failed')}`
  }
  if (event.type === 'verify') return `${d.dropped} dropped`
  if (event.type === 'round') return (d.questions ?? []).join('; ')
  if (event.type === 'report') {
    const gaps = (d.gaps ?? []).length
    return `${d.claims} claim(s) · ${d.dropped} dropped · ${d.sources} source(s), ${d.uncited} not cited · ${gaps} open gap(s)`
  }
  if (event.type === 'recall') {
    const tainted = (d.memories ?? []).filter((m: any) => m.tainted).length
    return [d.method === 'semantic' ? 'semantic match' : 'word match', tainted ? `${tainted} tainted` : '',
      d.brief ? `brief from ${d.brief.from_thread}` : '', d.note ?? ''].filter(Boolean).join(' · ')
  }
  if (event.type === 'handoff') return `${d.claims} claim(s) · ${d.gaps} gap(s) · untrusted`
  if (event.type === 'memory') return d.tainted ? `${d.id} · tainted` : d.id ?? ''
  if (event.type === 'lesson') return d.rejected ? d.reason : `${d.mode} · ${d.model}`
  if (event.type === 'expectation') {
    return d.phase === 'expect' ? '' : [d.expect ? `expected: ${d.expect}` : '', d.why ?? ''].filter(Boolean).join(' · ')
  }
  if (event.type === 'ledger') {
    return (d.entries ?? []).map((e: any) => `${e.id} ${e.status}`).join(' · ')
  }
  if (event.type === 'retrospective') return d.text ?? ''
  if (event.type === 'outline') return (d.points ?? []).join('; ')
  if (event.type === 'draft') return `${d.words} words · ${d.reason}${d.note ? ': ' + d.note : ''}`
  if (event.type === 'critique') {
    const open = [...(d.checks ?? []).filter((c: any) => !c.ok).map((c: any) => c.detail), ...(d.issues ?? [])]
    return [open.join('; '), d.note ?? '', d.guard ? `revision limit ${d.max_revisions} reached` : '']
      .filter(Boolean).join(' · ')
  }
  if (event.type === 'saved') {
    return `${d.words} words · style ${d.style}${(d.open_issues ?? []).length ? ` · ${d.open_issues.length} issue(s) open` : ''}`
  }
  if (event.type === 'tool_call' && d.branch) return d.branch
  if (event.type === 'monitor') {
    const found = (d.findings ?? []).join('; ') || d.reason
    return d.decision === 'continue' ? found : `${found} · replans ${d.replans} of ${d.max_replans}`
  }
  return ''
}
function body(event: AgentEvent): string {
  const d = event.data
  if (event.type === 'model_call' || event.type === 'refusal') return d.text ?? ''
  if (event.type === 'tool_call') return JSON.stringify(d.args, null, 2)
  if (event.type === 'tool_result' && !d.summary) return d.preview ?? ''
  return ''
}
const LABELS: Record<string, string> = {
  run_start: 'run', run_end: 'run', node: 'node', model_call: 'model', model_error: 'model', tool_call: 'tool',
  tool_result: 'result', approval_request: 'approval', approval_decision: 'approval', taint: 'taint',
  snapshot: 'snapshot', control: 'control', rewind: 'rewind', fork: 'fork',
  monitor: 'monitor', ask_human: 'question', human_answer: 'question',
  refusal: 'refusal', reroute: 'reroute', coverage: 'coverage',
  branch_start: 'branch', branch_end: 'branch', search: 'search', source: 'source', verify: 'verify',
  round: 'round', report: 'report',
  recall: 'memory', handoff: 'handoff', memory: 'memory', lesson: 'lesson', outline: 'outline', draft: 'draft',
  critique: 'critique', saved: 'draft',
  backoff: 'rate limit', rotation: 'rotation', escalation: 'escalation', blocked: 'blocked', critic: 'critic',
  compaction: 'summary', expectation: 'expect', ledger: 'ledger', retrospective: 'review', turn: 'prompt',
}

// --- filters, kept in the URL ---------------------------------------------
const filterType = computed(() => (typeof route.query.type === 'string' ? route.query.type : ''))
const filterNode = computed(() => (typeof route.query.node === 'string' ? route.query.node : ''))
const filterText = computed(() => (typeof route.query.q === 'string' ? route.query.q : ''))
const selected = computed(() => Number(route.query.event) || 0)

function setQuery(change: Record<string, string | undefined>): void {
  const query = { ...route.query, ...change }
  for (const key of Object.keys(query)) if (!query[key]) delete query[key]
  void router.replace({ query })
}

interface Row {
  event: AgentEvent
  node: string
  nodeEvent: number
}
// Each event with the node it happened under.
const rows = computed<Row[]>(() => {
  let node = ''
  let nodeEvent = 0
  return props.view.events.map((event) => {
    if (event.type === 'node') {
      node = event.data.name
      nodeEvent = event.id
    }
    return { event, node, nodeEvent }
  })
})
const typeOptions = computed(() => [...new Set(props.view.events.map((e) => e.type))].sort())
const nodeOptions = computed(() => [...new Set(rows.value.map((r) => r.node).filter(Boolean))])
const filtering = computed(() => !!(filterType.value || filterNode.value || filterText.value))
const shown = computed(() => {
  const needle = filterText.value.toLowerCase()
  return rows.value.filter(({ event, node, nodeEvent }) => {
    if (filterType.value && event.type !== filterType.value) return false
    if (filterNode.value && node !== filterNode.value) return false
    if (needle && !(title(event) + ' ' + JSON.stringify(event.data)).toLowerCase().includes(needle)) return false
    if (event.type !== 'node' && collapsed.has(nodeEvent)) return false
    return true
  })
})
function toggle(id: number): void {
  if (collapsed.has(id)) collapsed.delete(id)
  else collapsed.add(id)
}
function collapseAll(): void {
  const nodes = rows.value.filter((r) => r.event.type === 'node').map((r) => r.event.id)
  if (nodes.every((id) => collapsed.has(id))) collapsed.clear()
  else nodes.forEach((id) => collapsed.add(id))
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
    if (!following.value || selected.value) return
    await nextTick()
    const el = box.value
    if (el) el.scrollTop = el.scrollHeight
  },
)
// A selected event (from a click, or a link in the Result tab) is brought into view.
async function reveal(): Promise<void> {
  if (!selected.value) return
  await nextTick()
  const el = box.value?.querySelector(`[data-id="${selected.value}"]`)
  if (el) {
    following.value = false
    el.scrollIntoView({ block: 'nearest' })
  }
}
watch(() => [selected.value, props.view.events.length > 0], reveal)
onMounted(() => (selected.value ? reveal() : jump()))
</script>

<template>
  <div class="tl-wrap">
    <div class="filters" data-testid="timeline-filters">
      <q-select :model-value="filterType || null" :options="typeOptions" label="Event type" dense outlined
        clearable options-dense class="filter" data-testid="filter-type"
        @update:model-value="setQuery({ type: $event ?? undefined })" />
      <q-select :model-value="filterNode || null" :options="nodeOptions" label="Node" dense outlined clearable
        options-dense class="filter" data-testid="filter-node"
        @update:model-value="setQuery({ node: $event ?? undefined })" />
      <q-input :model-value="filterText" label="Search events" dense outlined clearable debounce="150"
        class="filter grow" data-testid="filter-text"
        @update:model-value="setQuery({ q: $event ? String($event) : undefined })" />
      <q-btn flat no-caps dense padding="xs sm" label="Collapse nodes" data-testid="collapse-all"
        @click="collapseAll" />
      <span v-if="filtering" class="muted" data-testid="filter-count">
        {{ shown.length }} of {{ view.events.length }}
      </span>
    </div>
    <div ref="box" class="timeline" data-testid="timeline" @scroll="onScroll">
      <div v-if="!view.events.length && liveText === null" class="state" data-testid="timeline-empty">
        {{ view.connected ? 'No events yet.' : 'Connecting to the event stream…' }}
      </div>
      <div v-else-if="!shown.length && filtering" class="state" data-testid="timeline-no-match">
        No events match the filter.
      </div>
      <div v-for="{ event } in shown" :key="event.id" class="ev" :class="[event.type, { selected: event.id === selected }]"
        role="button" tabindex="0" :aria-pressed="event.id === selected"
        data-testid="event" :data-type="event.type" :data-id="event.id"
        :data-backend="event.data.backend || null" :data-failover="event.data.failover ? 'true' : null"
        @click="setQuery({ event: String(event.id) })" @keydown.enter="setQuery({ event: String(event.id) })">
        <div class="kind">
          <q-btn v-if="event.type === 'node'" flat round dense size="xs"
            :icon="collapsed.has(event.id) ? 'chevron_right' : 'expand_more'"
            :aria-label="collapsed.has(event.id) ? 'Show events under this node' : 'Hide events under this node'"
            data-testid="collapse-node" @click.stop="toggle(event.id)" />
          {{ LABELS[event.type] ?? event.type }}
        </div>
        <div class="body">
          <div :data-testid="event.type === 'turn' ? 'turn-divider' : undefined">{{ title(event) }}</div>
          <div v-if="sub(event)" class="sub">{{ sub(event) }}</div>
          <pre v-if="body(event)" class="text" data-testid="event-text">{{ body(event) }}</pre>
        </div>
      </div>
      <div v-if="liveText !== null && !filtering" class="ev live" data-testid="live-call">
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
