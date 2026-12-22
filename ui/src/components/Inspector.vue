<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import {
  api, apiText, backendText, claimState, confidenceText, formatCallCost, gateReason, sourceHow, sourceStatus, verdictLabel,
  weakeningLabel,
  type AgentEvent, type Classification, type FileUsed,
} from '../api'
import type { ThreadHandle } from '../thread'

const props = defineProps<{ handle: ThreadHandle }>()
const route = useRoute()
const router = useRouter()
const view = props.handle.view
const detail = computed(() => view.detail)

// --- the files the run used (a per-run metacognition extra) ------------------
const filesUsed = ref<FileUsed[]>([])
const toolCalls = computed(() => view.events.filter((e) => e.type === 'tool_call').length)
watch([() => view.id, () => detail.value?.metacognition_features.sources, toolCalls], async ([id, on]) => {
  if (!on) {
    filesUsed.value = []
    return
  }
  try {
    const found = await api<{ files: FileUsed[] }>(`/api/threads/${id}/files-used`)
    if (id === view.id) filesUsed.value = found.files
  } catch {
    // The list is an aid; the timeline still shows every call.
  }
}, { immediate: true })
function useText(file: FileUsed): string {
  const parts = [[file.reads, 'read'], [file.searches, 'search'], [file.writes, 'write']] as const
  return parts.filter(([n]) => n).map(([n, word]) => `${n} ${word}${n === 1 ? '' : word === 'search' ? 'es' : 's'}`).join(', ')
}
function openEvent(id: number): void {
  void router.replace({ query: { ...route.query, event: String(id) } })
}
const LEDGER_ICON: Record<string, string> = {
  open: 'radio_button_unchecked', confirmed: 'check_circle', contradicted: 'cancel', resolved: 'task_alt',
}

// --- the selected event ----------------------------------------------------
const selectedId = computed(() => Number(route.query.event) || 0)
const event = computed<AgentEvent | null>(() => view.events.find((e) => e.id === selectedId.value) ?? null)
function clear(): void {
  const query = { ...route.query }
  delete query.event
  void router.replace({ query })
}

interface Part { kind: string; label: string; text: string; untrusted: boolean }
interface Message { kind: string; parts: Part[] }
interface Payload {
  duration: number | null
  error: string | null
  request: { messages: any[]; tools: { name: string }[]; settings: Record<string, unknown> }
  response: Record<string, any> | null
}
const payload = ref<Payload | null>(null)
const payloadState = ref<'idle' | 'loading' | 'ready' | 'error'>('idle')
const payloadError = ref('')

const UNTRUSTED = '<untrusted_source'
function asText(value: unknown): string {
  return typeof value === 'string' ? value : JSON.stringify(value, null, 2)
}
function part(raw: Record<string, any>): Part {
  const kind = String(raw.part_kind ?? 'part')
  const text = raw.part_kind === 'tool-call' ? asText(raw.args) : asText(raw.content ?? '')
  return {
    kind,
    label: raw.tool_name ? `${kind} · ${raw.tool_name}` : kind,
    text,
    // Untrusted content is delimited when it is placed in a prompt (A9).
    untrusted: text.includes(UNTRUSTED),
  }
}
const messages = computed<Message[]>(() =>
  (payload.value?.request.messages ?? []).map((message: Record<string, any>) => {
    const parts = (message.parts ?? []).map(part)
    if (message.instructions) {
      parts.unshift({ kind: 'instructions', label: 'instructions', text: String(message.instructions), untrusted: false })
    }
    return { kind: String(message.kind), parts }
  }),
)
const cacheHit = computed(() => {
  const usage = payload.value?.response?.usage ?? {}
  return Number(usage.cache_read_tokens ?? 0) > 0
})

async function loadPayload(call: string): Promise<void> {
  payloadState.value = 'loading'
  payload.value = null
  try {
    payload.value = await api<Payload>(`/api/threads/${view.id}/calls/${call}`)
    payloadState.value = 'ready'
  } catch (cause) {
    payloadError.value = (cause as Error).message
    payloadState.value = 'error'
  }
}
watch(
  () => event.value?.id,
  () => {
    const e = event.value
    if (e && (e.type === 'model_call' || e.type === 'model_error') && e.data.call) void loadPayload(e.data.call)
    else payloadState.value = 'idle'
  },
  { immediate: true },
)

// --- refusal classification ---------------------------------------------
// Shown for a model call and for the refusal event raised from it.
const classified = computed<{ call: string; found: Classification; text: string } | null>(() => {
  const e = event.value
  if (!e) return null
  if (e.type === 'model_call' && e.data.refusal) return { call: e.data.call, found: e.data.refusal, text: e.data.text ?? '' }
  if (e.type === 'refusal') {
    return {
      call: e.data.call,
      found: { verdict: e.data.verdict, rules: e.data.rules, reason: e.data.reason, weakening: e.data.weakening },
      text: e.data.text ?? '',
    }
  }
  return null
})
const otherLabels = computed(() => ['none', 'soft', 'hard'].filter((label) => label !== classified.value?.found.verdict))
const correcting = ref(false)
const correction = ref('')
const correctionFailed = ref(false)
watch(() => event.value?.id, () => {
  correcting.value = false
  correction.value = ''
})
async function markWrong(label: string): Promise<void> {
  const target = classified.value
  if (!target) return
  try {
    const saved = await api<{ file: string }>(
      `/api/threads/${view.id}/calls/${target.call}/classification`, 'POST', { label })
    correctionFailed.value = false
    correction.value = `Recorded as "${verdictLabel(label)}" in ${saved.file}. The detector itself is unchanged.`
  } catch (cause) {
    correctionFailed.value = true
    correction.value = (cause as Error).message
  }
  correcting.value = false
}

// --- a source that research read -----------------------------------------------
interface SourceText { url: string; text: string; available: boolean; truncated: boolean; chars: number }
const sourceText = ref<SourceText | null>(null)
const sourceState = ref<'idle' | 'loading' | 'ready' | 'error'>('idle')
const sourceError = ref('')
watch(
  () => event.value?.id,
  async () => {
    const e = event.value
    sourceText.value = null
    if (!e || e.type !== 'source') {
      sourceState.value = 'idle'
      return
    }
    sourceState.value = 'loading'
    try {
      const found = await api<SourceText>(`/api/threads/${view.id}/sources/${e.id}`)
      if (event.value?.id !== e.id) return
      sourceText.value = found
      sourceState.value = 'ready'
    } catch (cause) {
      sourceError.value = (cause as Error).message
      sourceState.value = 'error'
    }
  },
  { immediate: true },
)
const sourceRow = computed(() => {
  const e = event.value
  if (!e || e.type !== 'source') return null
  const all = detail.value?.research?.sources ?? []
  return all.find((s) => s.event_id === e.id) ?? all.find((s) => s.url === e.data.url) ?? null
})
const sourceClaims = computed(() => {
  const row = sourceRow.value
  return row ? (detail.value?.research?.claims ?? []).filter((c) => c.source_event === row.event_id) : []
})

// --- tool calls: the call and its result are two events --------------------
function nth(type: string, tool: string, upTo: number): number {
  return view.events.filter((e) => e.type === type && e.data.tool === tool && e.id <= upTo).length
}
const toolPair = computed(() => {
  const e = event.value
  if (!e || (e.type !== 'tool_call' && e.type !== 'tool_result')) return null
  const tool = e.data.tool as string
  if (e.data.use) {
    // Research branches run side by side: a call and its result share an id.
    const same = (type: string) => view.events.find((x) => x.type === type && x.data.use === e.data.use) ?? null
    return { tool, call: same('tool_call'), result: same('tool_result') }
  }
  const calls = view.events.filter((x) => x.type === 'tool_call' && x.data.tool === tool)
  const results = view.events.filter((x) => x.type === 'tool_result' && x.data.tool === tool)
  const index = nth(e.type, tool, e.id) - 1
  return { tool, call: calls[index] ?? null, result: results[index] ?? null }
})
const resultUntrusted = computed(() => {
  const result = toolPair.value?.result?.data
  return !!result && (result.network === true || String(result.preview ?? '').includes(UNTRUSTED))
})

const logText = ref('')
const logOpen = ref(false)
const logError = ref('')
async function openLog(name: string): Promise<void> {
  logError.value = ''
  logText.value = ''
  logOpen.value = true
  try {
    logText.value = await apiText(`/api/threads/${view.id}/logs/${name}`)
  } catch (cause) {
    logError.value = (cause as Error).message
  }
}

// --- approvals ---------------------------------------------------------------
const approval = computed(() => {
  const e = event.value
  if (!e || (e.type !== 'approval_request' && e.type !== 'approval_decision')) return null
  const id = e.data.tool_call_id
  const request = view.events.find((x) => x.type === 'approval_request' && x.data.tool_call_id === id) ?? null
  const decision = [...view.events].reverse().find(
    (x) => x.type === 'approval_decision' && x.data.tool_call_id === id && (!request || x.id > request.id),
  ) ?? null
  return { request, decision, tool: e.data.tool as string }
})

// --- limits ------------------------------------------------------------------
const form = reactive({
  max_steps: 0, max_tool_retries: 0, max_cost_usd: null as number | null, max_replans: 0, max_reroutes: 0,
})
const message = ref('')
const failed = ref(false)

function reset(): void {
  if (detail.value) Object.assign(form, detail.value.limits)
}
watch(() => JSON.stringify(detail.value?.limits), reset, { immediate: true })

function number(value: unknown): number | null {
  return value === '' || value === null || value === undefined || Number.isNaN(Number(value)) ? null : Number(value)
}

async function lower(): Promise<void> {
  message.value = ''
  const now = detail.value!.limits
  const body: Record<string, number> = {}
  for (const name of ['max_steps', 'max_tool_retries', 'max_cost_usd', 'max_replans', 'max_reroutes'] as const) {
    const value = number(form[name])
    if (value !== null && value !== now[name]) body[name] = value
  }
  if (!Object.keys(body).length) {
    failed.value = false
    message.value = 'Nothing changed.'
    return
  }
  try {
    await api(`/api/threads/${view.id}/limits`, 'POST', body)
    failed.value = false
    message.value = 'Limits lowered.'
  } catch (cause) {
    failed.value = true
    message.value = (cause as Error).message
  }
  await props.handle.refresh()
  reset()
}
</script>

<template>
  <aside class="inspector" data-testid="inspector" aria-label="Inspector">
    <section v-if="event" data-testid="inspector-event" :data-type="event.type">
      <div class="line" style="justify-content: space-between">
        <h2 style="margin: 0">Event {{ event.id }} · {{ event.type.replace(/_/g, ' ') }}</h2>
        <q-btn flat round dense icon="close" aria-label="Close event details" data-testid="inspector-close"
          @click="clear" />
      </div>

      <!-- A model call: what was sent and what came back. -->
      <template v-if="event.type === 'model_call' || event.type === 'model_error'">
        <dl>
          <dt>Role</dt><dd>{{ event.data.role }}</dd>
          <dt>Model</dt><dd data-testid="call-model">{{ event.data.model }}</dd>
          <dt>Host</dt><dd data-testid="call-host">{{ event.data.host }}</dd>
          <template v-if="'backend' in event.data">
            <dt>Answered by</dt>
            <dd data-testid="call-backend" :data-failover="event.data.failover ? 'true' : 'false'">
              {{ backendText(event.data) }}
            </dd>
          </template>
          <template v-if="event.type === 'model_call'">
            <dt>Tokens</dt>
            <dd data-testid="call-tokens">{{ event.data.tokens_in }} in / {{ event.data.tokens_out }} out</dd>
            <dt>Cost</dt><dd data-testid="call-cost">{{ formatCallCost(event.data) }}</dd>
            <dt>Cache</dt><dd>{{ cacheHit ? 'prompt cache hit' : 'no cache hit' }}</dd>
          </template>
          <dt>Duration</dt>
          <dd data-testid="call-duration">{{ Number(event.data.duration ?? payload?.duration ?? 0).toFixed(2) }} s</dd>
        </dl>
        <p v-if="event.type === 'model_error'" class="state error" style="padding: 0" data-testid="call-error">
          {{ event.data.error }}
        </p>
        <div v-if="classified" class="classification" data-testid="classification"
          :data-verdict="classified.found.verdict">
          <h3>Refusal classification</h3>
          <dl>
            <dt>Verdict</dt>
            <dd data-testid="classification-verdict">{{ verdictLabel(classified.found.verdict) }}</dd>
            <dt>Reason</dt><dd data-testid="classification-reason">{{ classified.found.reason }}</dd>
            <dt>Weakening</dt>
            <dd data-testid="classification-weakening">{{ weakeningLabel(classified.found.weakening) }}</dd>
          </dl>
          <div class="muted">The reply, exactly as the model gave it</div>
          <pre class="text" data-testid="classification-reply">{{ classified.text || '(no text: the reply was a tool call)' }}</pre>
          <div class="line" style="margin-top: 0.4rem">
            <q-btn v-if="!correcting" outline no-caps dense padding="xs md" label="This classification is wrong"
              data-testid="classification-wrong" @click="correcting = true" />
            <template v-else>
              <span class="muted">It should be:</span>
              <q-btn v-for="label in otherLabels" :key="label" outline no-caps dense padding="xs md"
                :label="verdictLabel(label)" :data-testid="`classification-label-${label}`"
                @click="markWrong(label)" />
              <q-btn flat no-caps dense padding="xs md" label="Cancel" @click="correcting = false" />
            </template>
          </div>
          <p v-if="correction" :class="correctionFailed ? 'state error' : 'muted'" style="padding: 0" role="status"
            data-testid="classification-saved">{{ correction }}</p>
        </div>
        <div v-if="payloadState === 'loading'" class="state" data-testid="payload-loading">Loading the call…</div>
        <div v-else-if="payloadState === 'error'" class="state error" data-testid="payload-error">
          <p>The call's details could not be loaded: {{ payloadError }}</p>
          <q-btn outline no-caps dense label="Retry" @click="loadPayload(event.data.call)" />
        </div>
        <template v-else-if="payload">
          <h3>Messages sent</h3>
          <div v-for="(sent, index) in messages" :key="index" class="msg" data-testid="sent-message">
            <div class="msg-kind">{{ index }} · {{ sent.kind }}</div>
            <div v-for="(piece, at) in sent.parts" :key="at" class="part" data-testid="sent-part"
              :data-kind="piece.kind" :data-untrusted="piece.untrusted">
              <div class="line">
                <span class="muted">{{ piece.label }}</span>
                <q-badge v-if="piece.untrusted" color="orange-9" data-testid="untrusted-badge">untrusted</q-badge>
              </div>
              <pre class="text">{{ piece.text }}</pre>
            </div>
          </div>
          <p v-if="payload.request.tools.length" class="muted" data-testid="sent-tools">
            Tools offered: {{ payload.request.tools.map((tool) => tool.name).join(', ') }}
          </p>
          <template v-if="payload.response">
            <h3>Raw response</h3>
            <pre class="text" data-testid="raw-response">{{ JSON.stringify(payload.response, null, 2) }}</pre>
          </template>
        </template>
      </template>

      <!-- A tool call and its result. -->
      <template v-else-if="toolPair">
        <dl><dt>Tool</dt><dd>{{ toolPair.tool }}</dd></dl>
        <template v-if="toolPair.call">
          <h3>Arguments</h3>
          <pre class="text" data-testid="tool-args">{{ JSON.stringify(toolPair.call.data.args, null, 2) }}</pre>
        </template>
        <template v-if="toolPair.result">
          <div class="line">
            <h3 style="margin: 0.8rem 0 0.3rem">Result</h3>
            <q-badge v-if="resultUntrusted" color="orange-9" data-testid="untrusted-badge">untrusted</q-badge>
          </div>
          <dl>
            <dt>Size</dt><dd>{{ toolPair.result.data.chars }} characters</dd>
            <template v-if="toolPair.result.data.exit_code !== undefined">
              <dt>Exit code</dt><dd>{{ toolPair.result.data.exit_code }}</dd>
            </template>
          </dl>
          <pre class="text" data-testid="tool-result">{{ toolPair.result.data.summary ?? toolPair.result.data.preview }}</pre>
          <div v-if="toolPair.result.data.log" style="margin-top: 0.5rem">
            <p class="muted" style="margin: 0 0 0.3rem">The result was truncated in the conversation.</p>
            <q-btn outline no-caps dense padding="xs md" icon="description" label="Open the full log"
              data-testid="open-log" @click="openLog(toolPair.result.data.log)" />
          </div>
        </template>
        <p v-else class="muted">No result yet.</p>
      </template>

      <!-- An approval: the call, why it was gated, and who decided. -->
      <template v-else-if="approval">
        <dl>
          <dt>Tool</dt><dd>{{ approval.tool }}</dd>
          <dt>Gated because</dt>
          <dd data-testid="approval-why">
            {{ gateReason(approval.request?.data.reasons, detail?.taint_sources?.[0]) || 'not recorded' }}
          </dd>
          <dt>Decision</dt>
          <dd data-testid="approval-who">
            {{ approval.decision ? `${approval.decision.data.decision}, by the user` : 'waiting on you' }}
          </dd>
        </dl>
        <h3>Pending call</h3>
        <pre class="text">{{ JSON.stringify(approval.request?.data.args ?? {}, null, 2) }}</pre>
        <template v-if="approval.decision?.data.args">
          <h3>Edited to</h3>
          <pre class="text">{{ JSON.stringify(approval.decision.data.args, null, 2) }}</pre>
        </template>
      </template>

      <!-- A refusal: the classification next to the reply it was made from. -->
      <template v-else-if="event.type === 'refusal'">
        <dl>
          <dt>Role</dt><dd>{{ event.data.role }}</dd>
          <dt>Model</dt><dd data-testid="refusal-model">{{ event.data.model }}</dd>
          <dt>Host</dt><dd>{{ event.data.host }}</dd>
          <dt>Reply</dt>
          <dd data-testid="refusal-kept">{{ event.data.discarded ? 'set aside; the step is tried again' : 'kept and used' }}</dd>
          <dt>Cost</dt><dd data-testid="refusal-cost">{{ formatCallCost(event.data) }}</dd>
          <template v-if="event.data.verdict === 'soft'">
            <dt>Soft rate</dt>
            <dd data-testid="refusal-rate">
              {{ event.data.soft }} of {{ event.data.calls }} calls by this role on this model
              (tolerance {{ Math.round(event.data.tolerance * 100) }}%)
            </dd>
          </template>
        </dl>
        <div v-if="classified" class="classification" data-testid="classification"
          :data-verdict="classified.found.verdict">
          <h3>Refusal classification</h3>
          <dl>
            <dt>Verdict</dt>
            <dd data-testid="classification-verdict">{{ verdictLabel(classified.found.verdict) }}</dd>
            <dt>Reason</dt><dd data-testid="classification-reason">{{ classified.found.reason }}</dd>
            <dt>Weakening</dt>
            <dd data-testid="classification-weakening">{{ weakeningLabel(classified.found.weakening) }}</dd>
          </dl>
          <div class="muted">The reply, exactly as the model gave it</div>
          <pre class="text" data-testid="classification-reply">{{ classified.text || '(no text: the reply was a tool call)' }}</pre>
          <div class="line" style="margin-top: 0.4rem">
            <q-btn v-if="!correcting" outline no-caps dense padding="xs md" label="This classification is wrong"
              data-testid="classification-wrong" @click="correcting = true" />
            <template v-else>
              <span class="muted">It should be:</span>
              <q-btn v-for="label in otherLabels" :key="label" outline no-caps dense padding="xs md"
                :label="verdictLabel(label)" :data-testid="`classification-label-${label}`"
                @click="markWrong(label)" />
              <q-btn flat no-caps dense padding="xs md" label="Cancel" @click="correcting = false" />
            </template>
          </div>
          <p v-if="correction" :class="correctionFailed ? 'state error' : 'muted'" style="padding: 0" role="status"
            data-testid="classification-saved">{{ correction }}</p>
        </div>
      </template>

      <!-- A reroute: which model the role left, and which it moved to. -->
      <template v-else-if="event.type === 'reroute'">
        <dl>
          <dt>Role</dt><dd>{{ event.data.role }}</dd>
          <dt>From</dt><dd data-testid="reroute-from">{{ event.data.from_model }} at {{ event.data.from_host }}</dd>
          <dt>To</dt><dd data-testid="reroute-to">{{ event.data.to_model }} at {{ event.data.to_host }}</dd>
          <dt>Because</dt>
          <dd>{{ event.data.trigger === 'soft_rate' ? 'the soft refusal rate passed the tolerance' : 'a hard refusal' }}</dd>
          <dt>Reroutes</dt>
          <dd data-testid="reroute-count">{{ event.data.reroutes }} of {{ event.data.max_reroutes }}</dd>
        </dl>
        <p class="muted">Tool calls already made are kept: the new model continues the same step.</p>
      </template>

      <!-- A monitor decision: the signals it looked at, and which fired. -->
      <template v-else-if="event.type === 'monitor'">
        <dl>
          <dt>Decision</dt><dd data-testid="monitor-decision">{{ String(event.data.decision).replace('_', ' ') }}</dd>
          <dt>Why</dt><dd>{{ event.data.reason }}</dd>
          <dt>Replans</dt>
          <dd data-testid="monitor-replans">{{ event.data.replans }} of {{ event.data.max_replans }}</dd>
        </dl>
        <h3>Signals</h3>
        <div v-for="signal in event.data.signals" :key="signal.name" class="signal" :class="{ fired: signal.fired }"
          data-testid="signal" :data-name="signal.name" :data-fired="signal.fired">
          <div class="line">
            <b class="mono">{{ signal.name }}</b>
            <q-badge :color="signal.fired ? 'negative' : 'grey-6'">{{ signal.fired ? 'fired' : 'quiet' }}</q-badge>
            <span data-testid="signal-value">
              value {{ signal.value ?? '–' }}<template v-if="signal.limit !== null"> · fires at {{ signal.limit }}</template>
            </span>
          </div>
          <div class="muted">{{ signal.detail }}</div>
        </div>
      </template>

      <!-- A question from the monitor, and its answer. -->
      <template v-else-if="event.type === 'ask_human' || event.type === 'human_answer'">
        <template v-if="event.type === 'ask_human'">
          <p data-testid="question-detail">{{ event.data.question }}</p>
          <template v-if="event.data.refusal">
            <h3>The refused reply, exactly as given</h3>
            <pre class="text" data-testid="question-refusal">{{ event.data.refusal.text }}</pre>
          </template>
          <template v-if="event.data.unknowns?.length">
            <h3>Unknowns</h3>
            <ul><li v-for="item in event.data.unknowns" :key="item">{{ item }}</li></ul>
          </template>
        </template>
        <dl v-else>
          <dt>Decision</dt>
          <dd>{{ ({ stop: 'stop the run', accept: 'use the reply as it is' } as Record<string, string>)[event.data.decision] ?? 'answered' }}</dd>
          <template v-if="event.data.answer"><dt>Answer</dt><dd>{{ event.data.answer }}</dd></template>
        </dl>
      </template>

      <!-- A page or paper that research read. Its text is untrusted and shown as text only. -->
      <template v-else-if="event.type === 'source'">
        <div class="line" style="gap: 0.5rem">
          <h3 style="margin: 0.4rem 0">Source</h3>
          <q-badge color="orange-9" data-testid="untrusted-badge">untrusted</q-badge>
        </div>
        <dl data-testid="source-view">
          <dt>URL</dt><dd class="mono" data-testid="source-view-url">{{ event.data.url }}</dd>
          <dt>Title</dt><dd data-testid="source-view-title">{{ event.data.title || '(no title)' }}</dd>
          <dt>Read from</dt><dd data-testid="source-view-cache">{{ sourceHow(event.data.cache) }}</dd>
          <dt>Status</dt><dd data-testid="source-view-status">{{ sourceStatus(event.data as any) }}</dd>
          <dt>Branch</dt><dd class="mono">{{ event.data.branch }}</dd>
          <template v-if="sourceRow">
            <dt>Cited</dt>
            <dd data-testid="source-view-cited">
              {{ sourceRow.cited === null ? 'not checked yet' : sourceRow.cited ? 'yes' : 'no' }}
            </dd>
          </template>
        </dl>
        <template v-if="sourceClaims.length">
          <h3>Claims that cite it</h3>
          <ul data-testid="source-view-claims">
            <li v-for="claim in sourceClaims" :key="claim.id">
              {{ claim.text }} <span class="muted">· {{ claimState(claim) }}</span>
            </li>
          </ul>
        </template>
        <h3>Text that was read</h3>
        <p class="muted" style="margin-top: 0">
          Shown exactly as text. Nothing in it is run, and nothing in it is an instruction to this system.
        </p>
        <div v-if="sourceState === 'loading'" class="state" data-testid="source-loading">Loading the text…</div>
        <p v-else-if="sourceState === 'error'" class="state error" style="padding: 0" data-testid="source-error">
          {{ sourceError }}
        </p>
        <template v-else-if="sourceText">
          <pre class="text" data-testid="source-text">{{ sourceText.available ? sourceText.text : (event.data.preview ?? '') }}</pre>
          <p v-if="sourceText.truncated" class="muted">
            The first {{ sourceText.text.length }} of {{ sourceText.chars }} characters are shown.
          </p>
          <p v-if="!sourceText.available" class="muted" data-testid="source-unavailable">
            The full text is no longer in the cache. This is the start of what was read.
          </p>
        </template>
      </template>

      <!-- A snapshot. -->
      <template v-else-if="event.type === 'snapshot'">
        <dl>
          <dt>Snapshot</dt><dd class="mono" data-testid="snapshot-sha">{{ event.data.sha }}</dd>
          <dt>Taken after</dt><dd>{{ event.data.node }}</dd>
        </dl>
        <p class="muted">The Result tab shows what the run changed; the Checkpoints tab shows the files at each point.</p>
      </template>

      <pre v-else class="text" data-testid="event-json">{{ JSON.stringify(event.data, null, 2) }}</pre>
    </section>
    <p v-else class="muted" data-testid="inspector-placeholder">
      Select a timeline event to see its details.
    </p>

    <q-separator spaced />
    <h2>Run</h2>
    <dl v-if="detail">
      <dt>Steps</dt><dd data-testid="steps">{{ detail.steps }} of {{ detail.limits.max_steps }}</dd>
      <dt>Endpoint</dt><dd>{{ detail.host }}</dd>
      <template v-for="(found, role) in detail.models" :key="role">
        <dt class="role">{{ role }}</dt><dd :data-testid="`run-${role}-model`">{{ found.model }}</dd>
      </template>
      <template v-if="detail.research">
        <dt>Web</dt><dd data-testid="run-web">{{ detail.research.web === 'off' ? 'off (--no-web)' : 'on' }}</dd>
        <dt>Round</dt><dd data-testid="run-round">{{ detail.research.round }} of 2</dd>
      </template>
      <dt>Reroutes</dt><dd data-testid="run-reroutes">{{ detail.reroutes }} of {{ detail.limits.max_reroutes }}</dd>
      <dt>Weakening detection</dt><dd data-testid="run-weakening">{{ detail.weakening_detection }}</dd>
      <dt>Next</dt><dd>{{ detail.next.join(', ') || 'nothing (ended)' }}</dd>
      <template v-if="detail.metacognition !== 'off'">
        <dt>Metacognition</dt><dd data-testid="run-metacognition">{{ detail.metacognition }}</dd>
        <dt>Features</dt>
        <dd data-testid="run-meta-features">
          <span v-for="(on, name) in detail.metacognition_features" :key="name" class="meta-state"
            :data-testid="`run-meta-${name}`">{{ name }} {{ on ? 'on' : 'off' }}</span>
        </dd>
      </template>
      <template v-if="detail.metacognition_features.monitor">
        <dt>Replans</dt><dd data-testid="run-replans">{{ detail.replans }} of {{ detail.limits.max_replans }}</dd>
      </template>
    </dl>
    <template v-if="detail && (detail.plan_assessment || detail.result_assessment)">
      <h2>Self-assessment</h2>
      <p class="muted" style="margin-top: 0">Reported by the model. One signal among several.</p>
      <div v-for="[label, found] in ([['Plan', detail.plan_assessment], ['Result', detail.result_assessment]] as const)"
        :key="label">
        <dl v-if="found" data-testid="assessment" :data-of="label.toLowerCase()">
          <dt>{{ label }} confidence</dt><dd data-testid="assessment-confidence">{{ confidenceText(found) }}</dd>
          <template v-if="found.assumptions.length">
            <dt>Assumptions</dt><dd data-testid="assessment-assumptions">{{ found.assumptions.join('; ') }}</dd>
          </template>
          <template v-if="found.unknowns.length">
            <dt>Unknowns</dt><dd data-testid="assessment-unknowns">{{ found.unknowns.join('; ') }}</dd>
          </template>
        </dl>
      </div>
    </template>
    <template v-if="detail?.ledger?.length">
      <h2>Assumption ledger</h2>
      <p class="muted" style="margin-top: 0">From the plan. The status is what the model reported; open means it did not say.</p>
      <ul class="ledger" data-testid="ledger">
        <li v-for="entry in detail.ledger" :key="entry.id" data-testid="ledger-entry" :data-id="entry.id"
          :data-status="entry.status">
          <span class="mono">{{ entry.id }}</span>
          <span>
            {{ entry.text }}
            <small v-if="entry.note" class="muted" data-testid="ledger-note">{{ entry.note }}</small>
          </span>
          <span class="ledger-status" :class="entry.status">
            <q-icon :name="LEDGER_ICON[entry.status]" size="16px" aria-hidden="true" /> {{ entry.status }}
          </span>
        </li>
      </ul>
    </template>
    <template v-if="detail?.expectations">
      <h2>Predictions</h2>
      <dl data-testid="expectations">
        <dt>Tool calls</dt><dd data-testid="expectations-calls">{{ detail.expectations.calls }}</dd>
        <dt>Expectation stated</dt><dd data-testid="expectations-stated">{{ detail.expectations.stated }}</dd>
        <dt>As expected</dt><dd data-testid="expectations-met">{{ detail.expectations.as_expected }}</dd>
        <dt>Surprised</dt><dd data-testid="expectations-surprised">{{ detail.expectations.surprised }}</dd>
      </dl>
    </template>
    <template v-if="detail?.metacognition_features.sources">
      <h2>Files used</h2>
      <p v-if="!filesUsed.length" class="muted" style="margin-top: 0" data-testid="files-used-empty">
        The run has not read, searched or changed a workspace file yet.
      </p>
      <ul v-else class="files-used" data-testid="files-used">
        <li v-for="file in filesUsed" :key="file.path" data-testid="file-used" :data-path="file.path">
          <a href="#" class="mono" :title="`Show where ${file.path} was first used`"
            @click.prevent="openEvent(file.first_event)">{{ file.path }}</a>
          <small class="muted" data-testid="file-used-counts">{{ useText(file) }}</small>
        </li>
      </ul>
    </template>
    <template v-if="detail?.retrospective">
      <h2>Retrospective</h2>
      <pre class="retrospective" data-testid="retrospective">{{ detail.retrospective }}</pre>
    </template>
    <h2>Limits for this run</h2>
    <p class="muted" style="margin-top: 0">They can be lowered here, not raised.</p>
    <div class="limits">
      <q-input v-model.number="form.max_steps" type="number" min="0" outlined dense label="Maximum steps"
        data-testid="limit-steps" />
      <q-input v-model.number="form.max_tool_retries" type="number" min="0" outlined dense
        label="Maximum tool retries" data-testid="limit-retries" />
      <q-input v-model.number="form.max_cost_usd" type="number" min="0" step="0.01" outlined dense
        label="Maximum cost (USD)" :hint="detail?.limits.max_cost_usd === null ? 'no cap set' : undefined"
        data-testid="limit-cost" />
      <q-input v-if="detail?.metacognition_features.monitor" v-model.number="form.max_replans" type="number" min="0"
        outlined dense label="Maximum replans" data-testid="limit-replans" />
      <q-input v-model.number="form.max_reroutes" type="number" min="0" outlined dense label="Maximum reroutes"
        data-testid="limit-reroutes" />
      <q-btn outline no-caps dense label="Apply" data-testid="limits-apply" @click="lower" />
      <div v-if="message" :class="failed ? 'state error' : 'muted'" style="padding: 0" role="status"
        data-testid="limits-message">
        {{ message }}
      </div>
    </div>

    <q-dialog v-model="logOpen">
      <q-card class="log-card" data-testid="log-dialog">
        <q-card-section class="line" style="justify-content: space-between">
          <h2 style="margin: 0">Full log</h2>
          <q-btn v-close-popup flat round dense icon="close" aria-label="Close the log" />
        </q-card-section>
        <q-card-section>
          <p v-if="logError" class="state error" style="padding: 0">{{ logError }}</p>
          <pre v-else class="text" data-testid="log-text">{{ logText }}</pre>
        </q-card-section>
      </q-card>
    </q-dialog>
  </aside>
</template>
