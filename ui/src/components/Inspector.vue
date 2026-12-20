<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import { api } from '../api'
import type { ThreadHandle } from '../thread'

const props = defineProps<{ handle: ThreadHandle }>()
const detail = computed(() => props.handle.view.detail)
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
    await api(`/api/threads/${props.handle.view.id}/limits`, 'POST', body)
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
    <h2 style="margin-top: 1.2rem">Event details</h2>
    <p class="muted" data-testid="inspector-placeholder">
      Details of a selected timeline event (messages sent, tool results, approval reasons) arrive in Phase 4.
    </p>
  </aside>
</template>
