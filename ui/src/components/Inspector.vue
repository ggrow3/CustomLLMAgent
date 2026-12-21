<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { api, apiText, formatCallCost, gateReason, type AgentEvent } from '../api'
import type { ThreadHandle } from '../thread'

const props = defineProps<{ handle: ThreadHandle }>()
const route = useRoute()
const router = useRouter()
const view = props.handle.view
const detail = computed(() => view.detail)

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

// --- tool calls: the call and its result are two events --------------------
function nth(type: string, tool: string, upTo: number): number {
  return view.events.filter((e) => e.type === type && e.data.tool === tool && e.id <= upTo).length
}
const toolPair = computed(() => {
  const e = event.value
  if (!e || (e.type !== 'tool_call' && e.type !== 'tool_result')) return null
  const tool = e.data.tool as string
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
const form = reactive({ max_steps: 0, max_tool_retries: 0, max_cost_usd: null as number | null })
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
  for (const name of ['max_steps', 'max_tool_retries', 'max_cost_usd'] as const) {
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
      <dt>Next</dt><dd>{{ detail.next.join(', ') || 'nothing (ended)' }}</dd>
    </dl>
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
