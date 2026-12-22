<script setup lang="ts">
import { computed } from 'vue'
import { formatCost, formatRefused, statusLabel } from '../api'
import type { ThreadView } from '../thread'

const props = defineProps<{ view: ThreadView }>()
const detail = computed(() => props.view.detail)
const tainted = computed(() => !!detail.value?.tainted || props.view.taint !== null)
// The first URL that was read, if there is one; otherwise the first source of any kind.
const taintFirst = computed(() => {
  const all = detail.value?.taint_sources ?? []
  return all.find((s) => /^https?:/.test(s.ref)) ?? all[0] ?? props.view.taint
})
const taintTitle = computed(() => {
  const first = taintFirst.value
  if (!first) return 'No untrusted content has entered this thread.'
  const at = 'at' in first ? Number(first.at) : 0
  const when = at ? new Date(at * 1000).toLocaleString() : ''
  return `First source: ${first.kind} ${first.ref}${when ? ' at ' + when : ''}`
})
// What was paid for replies that were refused and set aside. It is inside the total.
const refused = computed(() => {
  const sum = { calls: 0, usd: 0, priced: 0, unknown: 0 }
  for (const event of props.view.events) {
    if (event.type !== 'refusal' || !event.data.discarded) continue
    sum.calls += 1
    sum.usd += event.data.cost_usd ?? 0
    if (event.data.cost_state === 'priced') sum.priced += 1
    else if (event.data.cost_state !== 'local') sum.unknown += 1
  }
  return sum
})
const tokens = computed(() => `${props.view.cost.tokens_in} in / ${props.view.cost.tokens_out} out`)
</script>

<template>
  <div v-if="detail" class="guard" data-testid="guard-bar">
    <q-chip dense outline class="chip" data-testid="guard-status"><span class="k">status</span><b>{{ statusLabel(detail.status) }}</b></q-chip>
    <q-chip dense outline class="chip" data-testid="guard-tier"><span class="k">safety</span><b>{{ detail.safety }}</b></q-chip>
    <q-chip dense outline class="chip" :class="{ tainted }" :title="taintTitle" data-testid="guard-taint">
      <span class="k">content</span><b>{{ tainted ? 'tainted' : 'clean' }}</b>
      <span v-if="tainted && taintFirst" class="taint-ref" data-testid="guard-taint-source">{{ taintFirst.ref }}</span>
    </q-chip>
    <q-chip dense outline class="chip" data-testid="guard-policy"><span class="k">policy</span><b>{{ detail.content_policy }}</b></q-chip>
    <q-chip dense outline class="chip" data-testid="guard-model"><span class="k">model</span><b>{{ detail.model }}</b></q-chip>
    <q-chip v-if="detail.metacognition_features.monitor" dense outline class="chip" data-testid="guard-replans"
      title="How many times the monitor has sent the work back to the planner, against the limit">
      <span class="k">replans</span><b>{{ detail.replans }} of {{ detail.limits.max_replans }}</b>
    </q-chip>
    <q-chip v-if="detail.ladder_size > 1 || detail.reroutes" dense outline class="chip" data-testid="guard-reroutes"
      title="How many times a refusal has moved a role to the next model in the ladder, against the limit">
      <span class="k">reroutes</span><b>{{ detail.reroutes }} of {{ detail.limits.max_reroutes }}</b>
    </q-chip>
    <span class="cost" data-testid="cost-header">
      <b data-testid="cost-total">{{ formatCost(view.cost) }}</b><br />
      <template v-if="refused.calls">
        <span class="muted" data-testid="cost-refused">{{ formatRefused(refused) }}</span><br />
      </template>
      <span class="muted" data-testid="cost-tokens">{{ tokens }} tokens</span>
    </span>
  </div>
</template>
