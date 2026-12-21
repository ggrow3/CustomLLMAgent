<script setup lang="ts">
import { computed } from 'vue'
import { formatCost, statusLabel } from '../api'
import type { ThreadView } from '../thread'

const props = defineProps<{ view: ThreadView }>()
const detail = computed(() => props.view.detail)
const tainted = computed(() => !!detail.value?.tainted || props.view.taint !== null)
const taintTitle = computed(() => {
  const first = detail.value?.taint_sources?.[0] ?? props.view.taint
  if (!first) return 'No untrusted content has entered this thread.'
  const at = 'at' in first ? Number(first.at) : 0
  const when = at ? new Date(at * 1000).toLocaleString() : ''
  return `First source: ${first.kind} ${first.ref}${when ? ' at ' + when : ''}`
})
const tokens = computed(() => `${props.view.cost.tokens_in} in / ${props.view.cost.tokens_out} out`)
</script>

<template>
  <div v-if="detail" class="guard" data-testid="guard-bar">
    <q-chip dense outline class="chip" data-testid="guard-status"><span class="k">status</span><b>{{ statusLabel(detail.status) }}</b></q-chip>
    <q-chip dense outline class="chip" data-testid="guard-tier"><span class="k">safety</span><b>{{ detail.safety }}</b></q-chip>
    <q-chip dense outline class="chip" :class="{ tainted }" :title="taintTitle" data-testid="guard-taint">
      <span class="k">content</span><b>{{ tainted ? 'tainted' : 'clean' }}</b>
    </q-chip>
    <q-chip dense outline class="chip" data-testid="guard-policy"><span class="k">policy</span><b>{{ detail.content_policy }}</b></q-chip>
    <q-chip dense outline class="chip" data-testid="guard-model"><span class="k">model</span><b>{{ detail.model }}</b></q-chip>
    <q-chip v-if="detail.metacognition !== 'off'" dense outline class="chip" data-testid="guard-replans"
      title="How many times the monitor has sent the work back to the planner, against the limit">
      <span class="k">replans</span><b>{{ detail.replans }} of {{ detail.limits.max_replans }}</b>
    </q-chip>
    <span class="cost" data-testid="cost-header">
      <b data-testid="cost-total">{{ formatCost(view.cost) }}</b><br />
      <span class="muted" data-testid="cost-tokens">{{ tokens }} tokens</span>
    </span>
  </div>
</template>
