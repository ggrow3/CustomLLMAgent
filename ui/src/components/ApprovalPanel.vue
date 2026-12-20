<script setup lang="ts">
import { reactive, ref } from 'vue'
import { api, reasonText, type PendingCall } from '../api'
import type { ThreadHandle } from '../thread'

const props = defineProps<{ handle: ThreadHandle }>()
type Choice = { decision: 'approve' | 'reject' | 'edit'; args?: Record<string, unknown>; message?: string }
const chosen = reactive<Record<string, Choice>>({})
const editing = reactive<Record<string, string>>({})
const rejecting = reactive<Record<string, string>>({})
const error = ref('')
const sending = ref(false)

function label(choice: Choice | undefined): string {
  return choice ? { approve: 'approved', reject: 'rejected', edit: 'edited' }[choice.decision] : ''
}
function clear(record: Record<string, unknown>): void {
  for (const key of Object.keys(record)) delete record[key]
}

async function decide(call: PendingCall, choice: Choice): Promise<void> {
  error.value = ''
  chosen[call.tool_call_id] = choice
  delete editing[call.tool_call_id]
  delete rejecting[call.tool_call_id]
  const calls = props.handle.view.detail?.pending ?? []
  if (!calls.every((c) => chosen[c.tool_call_id])) return // more calls in this request
  sending.value = true
  try {
    const decisions = Object.fromEntries(calls.map((c) => [c.tool_call_id, chosen[c.tool_call_id]]))
    await api(`/api/threads/${props.handle.view.id}/approve`, 'POST', { decisions })
    await props.handle.refresh()
  } catch (cause) {
    error.value = (cause as Error).message
  } finally {
    clear(chosen)
    sending.value = false
  }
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
</script>

<template>
  <section class="approval" data-testid="approval-panel" aria-label="Approval needed">
    <h2>Waiting on you</h2>
    <div v-for="call in handle.view.detail?.pending ?? []" :key="call.tool_call_id" class="call"
      data-testid="pending-call">
      <div class="line">
        <b data-testid="pending-tool">{{ call.tool }}</b>
        <span v-if="call.reasons.length" class="why" data-testid="pending-reason">{{ reasonText(call.reasons) }}</span>
        <span v-if="chosen[call.tool_call_id]" class="muted">{{ label(chosen[call.tool_call_id]) }}</span>
      </div>
      <pre class="args" data-testid="pending-args">{{ JSON.stringify(call.args, null, 2) }}</pre>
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
        <q-input v-model="rejecting[call.tool_call_id]" outlined dense label="Reason for the model (optional)"
          data-testid="reject-reason" />
        <div class="actions">
          <q-btn color="negative" unelevated no-caps dense padding="xs md" label="Reject" :disable="sending"
            data-testid="reject-confirm"
            @click="decide(call, { decision: 'reject', message: rejecting[call.tool_call_id] })" />
          <q-btn flat no-caps dense padding="xs md" label="Cancel" @click="delete rejecting[call.tool_call_id]" />
        </div>
      </template>
      <div v-else class="actions">
        <q-btn color="primary" unelevated no-caps dense padding="xs md" icon="check" label="Approve"
          :disable="sending" data-testid="approve" @click="decide(call, { decision: 'approve' })" />
        <q-btn outline no-caps dense padding="xs md" label="Edit" :disable="sending" data-testid="edit"
          @click="editing[call.tool_call_id] = JSON.stringify(call.args, null, 2)" />
        <q-btn outline color="negative" no-caps dense padding="xs md" label="Reject" :disable="sending"
          data-testid="reject" @click="rejecting[call.tool_call_id] = ''" />
      </div>
    </div>
    <p v-if="error" class="state error" style="padding: 0.5rem 0 0" role="alert" data-testid="approval-error">
      {{ error }}
    </p>
  </section>
</template>
