<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { confidenceText, gateReason, verdictLabel, type PendingCall } from '../api'
import { choiceFor, choiceLabel, choose, type Choice } from '../decisions'
import type { ThreadHandle } from '../thread'

const props = defineProps<{ handle: ThreadHandle }>()
const editing = reactive<Record<string, string>>({})
const rejecting = reactive<Record<string, string>>({})
const error = ref('')
const sending = ref(false)
const current = ref(0)
const answers = reactive<Record<string, string>>({})
const assessment = computed(() => props.handle.view.detail?.plan_assessment ?? null)

const id = computed(() => props.handle.view.id)
const calls = computed(() => props.handle.view.detail?.pending ?? [])
const source = computed(() => props.handle.view.detail?.taint_sources?.[0] ?? null)
const tainted = computed(() => !!props.handle.view.detail?.tainted)

watch(
  () => calls.value.map((call) => call.tool_call_id).join(','),
  () => {
    current.value = 0
  },
)

function move(step: number): void {
  if (calls.value.length) current.value = (current.value + step + calls.value.length) % calls.value.length
}

// After a decision, go to the next call that has none yet.
function advance(): void {
  const next = calls.value.findIndex((call) => !choiceFor(id.value, call.tool_call_id))
  if (next >= 0) current.value = next
}

async function decide(call: PendingCall, choice: Choice): Promise<void> {
  error.value = ''
  delete editing[call.tool_call_id]
  delete rejecting[call.tool_call_id]
  sending.value = true
  try {
    const sent = await choose(id.value, calls.value, call.tool_call_id, choice)
    if (sent) await props.handle.refresh()
    else advance()
  } catch (cause) {
    error.value = (cause as Error).message
  } finally {
    sending.value = false
  }
}

function startEdit(call: PendingCall): void {
  editing[call.tool_call_id] = JSON.stringify(call.args, null, 2)
}

function saveEdit(call: PendingCall): void {
  let args: unknown
  try {
    args = JSON.parse(editing[call.tool_call_id])
  } catch (cause) {
    error.value = `The edited arguments are not valid JSON: ${(cause as Error).message}`
    return
  }
  if (typeof args !== 'object' || args === null || Array.isArray(args)) {
    error.value = 'The edited arguments must be a JSON object.'
    return
  }
  void decide(call, { decision: 'edit', args: args as Record<string, unknown> })
}

// A click that Enter produced on the focused button is not an approval.
let lastKey = ''
function approveClick(event: Event, call: PendingCall): void {
  const byKeyboard = (event as MouseEvent).detail === 0 || (event as { qKeyEvent?: boolean }).qKeyEvent === true
  if (byKeyboard && lastKey === 'Enter') return
  void decide(call, { decision: 'approve' })
}

// Keyboard: a deliberate letter for each action. Enter never approves.
function onKey(event: KeyboardEvent): void {
  lastKey = event.key
  const target = event.target as HTMLElement | null
  if (event.ctrlKey || event.metaKey || event.altKey) return
  if (target && (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) || target.isContentEditable)) return
  const call = calls.value[current.value]
  if (!call || sending.value) return
  if (call.kind === 'question' && ['a', 'r', 'e'].includes(event.key)) {
    // A question is answered in words: the key goes to the answer box.
    document.querySelector<HTMLElement>('[data-testid="answer-text"]')?.focus()
    event.preventDefault()
    return
  }
  switch (event.key) {
    case 'a':
      void decide(call, { decision: 'approve' })
      break
    case 'r':
      rejecting[call.tool_call_id] = ''
      break
    case 'e':
      startEdit(call)
      break
    case 'j':
    case 'ArrowDown':
      move(1)
      break
    case 'k':
    case 'ArrowUp':
      move(-1)
      break
    default:
      return
  }
  event.preventDefault()
}
onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => window.removeEventListener('keydown', onKey))
</script>

<template>
  <section class="approval" data-testid="approval-panel" aria-label="Approval needed">
    <div class="line" style="justify-content: space-between">
      <h2 style="margin: 0">
        Waiting on you
        <span v-if="calls.length > 1" class="muted" data-testid="pending-count">· {{ calls.length }} items</span>
      </h2>
      <span class="keys muted" data-testid="approval-keys">
        <kbd>a</kbd> approve · <kbd>r</kbd> reject · <kbd>e</kbd> edit · <kbd>j</kbd>/<kbd>k</kbd> next/previous
      </span>
    </div>
    <div v-if="assessment" class="assessment" data-testid="plan-assessment">
      <div>
        Plan confidence: <b data-testid="plan-confidence">{{ confidenceText(assessment) }}</b>
        <span class="muted"> (reported by the model; one signal among several)</span>
      </div>
      <div v-if="assessment.assumptions.length" data-testid="plan-assumptions">
        <span class="muted">Assumptions:</span> {{ assessment.assumptions.join('; ') }}
      </div>
      <div v-if="assessment.unknowns.length" data-testid="plan-unknowns">
        <span class="muted">Unknowns:</span> {{ assessment.unknowns.join('; ') }}
      </div>
    </div>
    <div v-for="(call, index) in calls" :key="call.tool_call_id" class="call"
      :class="{ current: index === current && calls.length > 1 }" data-testid="pending-call"
      :data-current="index === current" :data-kind="call.kind ?? 'call'" @click="current = index">
      <template v-if="call.kind === 'question'">
        <div class="line">
          <b v-if="call.args.refusal" data-testid="refusal-heading">A model refused, and no model is left to try</b>
          <b v-else>The monitor has a question</b>
          <q-badge v-if="choiceFor(id, call.tool_call_id)" outline data-testid="pending-choice">
            {{ choiceLabel(choiceFor(id, call.tool_call_id)) }}
          </q-badge>
        </div>
        <p class="question" data-testid="question-text">{{ call.args.question }}</p>
        <template v-if="call.args.refusal">
          <div class="muted">
            The reply from <b>{{ (call.args.refusal as any).model }}</b>, exactly as it was given
            ({{ verdictLabel((call.args.refusal as any).verdict) }}: {{ (call.args.refusal as any).reason }})
          </div>
          <pre class="args refused" data-testid="refusal-text">{{ (call.args.refusal as any).text }}</pre>
        </template>
        <div v-if="(call.args.unknowns as string[] | undefined)?.length" data-testid="question-unknowns">
          <span class="muted">Unknowns the model listed:</span>
          <ul><li v-for="item in (call.args.unknowns as string[])" :key="item">{{ item }}</li></ul>
        </div>
        <q-input v-model="answers[call.tool_call_id]" type="textarea" outlined dense rows="3"
          label="Your answer" data-testid="answer-text" />
        <div class="actions">
          <q-btn color="primary" unelevated no-caps dense padding="xs md" label="Send answer"
            :disable="sending || !(answers[call.tool_call_id] ?? '').trim()" data-testid="answer-send"
            @click="decide(call, { decision: 'answer', answer: answers[call.tool_call_id].trim() })" />
          <q-btn v-if="call.args.refusal" outline no-caps dense padding="xs md" label="Use this reply as it is"
            :disable="sending" data-testid="answer-accept" @click="decide(call, { decision: 'accept' })" />
          <q-btn outline color="negative" no-caps dense padding="xs md" label="Stop the run" :disable="sending"
            data-testid="answer-stop" @click="decide(call, { decision: 'stop' })" />
        </div>
      </template>
      <template v-else>
      <div class="line">
        <b data-testid="pending-tool">{{ call.tool }}</b>
        <span v-if="call.reasons.length" class="why" data-testid="pending-reason">
          {{ gateReason(call.reasons, source) }}
        </span>
        <q-badge v-if="choiceFor(id, call.tool_call_id)" outline data-testid="pending-choice">
          {{ choiceLabel(choiceFor(id, call.tool_call_id)) }}
        </q-badge>
      </div>
      <p v-if="call.mcp" class="why" data-testid="pending-mcp" :data-classified="call.mcp.classified">
        Tool <span class="mono">{{ call.mcp.name }}</span> of MCP server
        <span class="mono">{{ call.mcp.server }}</span>:
        <template v-if="call.mcp.classified">classified as {{ call.mcp.kind }} in mcp.json.</template>
        <template v-else>not classified in mcp.json, so it is treated as a write.</template>
      </p>
      <p v-if="call.critic?.verdict === 'concern'" class="why" data-testid="critic-concern">
        Critic: {{ call.critic.reason || 'a concern, with no reason given' }}
      </p>
      <!-- A memory write shows what would be remembered, as text (`ui.md` U9). -->
      <div v-if="call.kind === 'memory_write'" class="memory-write" data-testid="memory-write">
        <template v-if="call.tool === 'save_memory'">
          <div class="muted">
            This would be saved to long-term memory and recalled in later runs
            <b v-if="tainted" data-testid="memory-write-tainted">
              · stored as tainted, because untrusted content has entered this thread
            </b>
          </div>
          <pre class="args" data-testid="memory-content">{{ call.args.text }}</pre>
        </template>
        <div v-else class="muted">
          This would delete memory <span class="mono" data-testid="memory-content">{{ call.args.memory_id }}</span>
        </div>
      </div>
      <pre v-else class="args" data-testid="pending-args">{{ JSON.stringify(call.args, null, 2) }}</pre>
      <template v-if="editing[call.tool_call_id] !== undefined">
        <q-input v-model="editing[call.tool_call_id]" type="textarea" outlined dense rows="6"
          label="Edited arguments (JSON)" data-testid="edit-args" />
        <div class="actions">
          <q-btn color="primary" unelevated no-caps dense padding="xs md" label="Run with these arguments"
            :disable="sending" data-testid="edit-save" @click="saveEdit(call)" />
          <q-btn flat no-caps dense padding="xs md" label="Cancel" @click="delete editing[call.tool_call_id]" />
        </div>
      </template>
      <template v-else-if="rejecting[call.tool_call_id] !== undefined">
        <q-input v-model="rejecting[call.tool_call_id]" outlined dense autofocus
          label="Reason for the model (optional)" data-testid="reject-reason"
          @keydown.enter.prevent="decide(call, { decision: 'reject', message: rejecting[call.tool_call_id] })"
          @keydown.esc="delete rejecting[call.tool_call_id]" />
        <div class="actions">
          <q-btn color="negative" unelevated no-caps dense padding="xs md" label="Reject" :disable="sending"
            data-testid="reject-confirm"
            @click="decide(call, { decision: 'reject', message: rejecting[call.tool_call_id] })" />
          <q-btn flat no-caps dense padding="xs md" label="Cancel" @click="delete rejecting[call.tool_call_id]" />
        </div>
      </template>
      <div v-else class="actions">
        <!-- Enter on the focused button does nothing: approving takes a click or the "a" key. -->
        <q-btn color="primary" unelevated no-caps dense padding="xs md" icon="check" label="Approve"
          :disable="sending" data-testid="approve" @click="approveClick($event, call)" />
        <q-btn outline no-caps dense padding="xs md" label="Edit" :disable="sending" data-testid="edit"
          @click="startEdit(call)" />
        <q-btn outline color="negative" no-caps dense padding="xs md" label="Reject" :disable="sending"
          data-testid="reject" @click="rejecting[call.tool_call_id] = ''" />
      </div>
      </template>
    </div>
    <p v-if="error" class="state error" style="padding: 0.5rem 0 0" role="alert" data-testid="approval-error">
      {{ error }}
    </p>
  </section>
</template>
