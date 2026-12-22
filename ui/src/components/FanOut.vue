<script setup lang="ts">
import { computed } from 'vue'
import { Handle, Position, VueFlow, type Edge, type Node } from '@vue-flow/core'
import '@vue-flow/core/dist/style.css'
import '@vue-flow/core/dist/theme-default.css'
import { formatCost, type Cost, type ResearchBranch } from '../api'
import { emptyCost, type ThreadView } from '../thread'

// A research run as it fans out: one node per branch, drawn when the branch
// starts, each with what it has cost so far.
const props = defineProps<{ view: ThreadView }>()
const emit = defineEmits<{ select: [branch: string]; node: [name: string] }>()

const branches = computed<ResearchBranch[]>(() => props.view.detail?.research?.branches ?? [])
const rounds = computed(() => [...new Set(branches.value.map((b) => b.round))].sort())
// The round each prompt's research starts at: a follow-up question fans out from the plan again.
const firstRounds = computed(() => new Set<number>([
  rounds.value[0],
  ...props.view.events.filter((e) => e.type === 'turn' && e.data.first_round).map((e) => e.data.first_round as number),
]))
const visited = computed(() => new Set(props.view.events.filter((e) => e.type === 'node').map((e) => e.data.name)))

// Cost per branch, added up from the model calls as they arrive.
const costs = computed(() => {
  const sums: Record<string, Cost> = {}
  for (const event of props.view.events) {
    const d = event.data
    if (event.type !== 'model_call' || !d.branch) continue
    const sum = (sums[d.branch] ??= emptyCost())
    sum.tokens_in += d.tokens_in ?? 0
    sum.tokens_out += d.tokens_out ?? 0
    sum.usd += d.cost_usd ?? 0
    if (d.cost_state === 'priced') sum.priced_calls += 1
    else if (d.cost_state === 'local') sum.local_calls += 1
    else sum.unknown_calls += 1
  }
  return sums
})
const calls = (cost: Cost | undefined) => (cost ? cost.priced_calls + cost.local_calls + cost.unknown_calls : 0)

const STATUS: Record<string, string> = {
  running: 'running', done: 'finished', refused: 'refused by every model', max_steps: 'stopped: step limit',
  cost_cap: 'stopped: cost cap',
}
const statusText = (status: string) => STATUS[status] ?? `stopped: ${status.replace(/_/g, ' ')}`

const BRANCH_X = 170
const VERIFY_X = 490
const SYNTH_X = 650
const ROW = 128
const fixed = (id: string, label: string, x: number, y: number): Node => ({
  id, type: 'step', position: { x, y }, data: { label, name: id }, sourcePosition: Position.Right,
  targetPosition: Position.Left, ariaLabel: label,
})
const nodes = computed<Node[]>(() => {
  const first = branches.value.filter((b) => b.round === rounds.value[0])
  const middle = (Math.max(first.length, 1) - 1) * ROW / 2
  const placed: Node[] = [fixed('PlanQueries', 'PlanQueries', 0, middle + 22)]
  let row = 0
  for (const round of rounds.value) {
    for (const branch of branches.value.filter((b) => b.round === round)) {
      placed.push({
        id: branch.id, type: 'branch', position: { x: BRANCH_X, y: row * ROW }, data: branch,
        ariaLabel: `Branch ${branch.id}: ${branch.question}, ${statusText(branch.status)}`,
      })
      row += 1
    }
  }
  placed.push(fixed('VerifyCitations', 'VerifyCitations', VERIFY_X, middle + 22))
  placed.push(fixed('SynthesizeReport', 'SynthesizeReport', SYNTH_X, middle + 22))
  return placed
})
const edges = computed<Edge[]>(() => {
  const made: Edge[] = [{ id: 'verify-synth', source: 'VerifyCitations', target: 'SynthesizeReport' }]
  for (const branch of branches.value) {
    const from = firstRounds.value.has(branch.round) ? 'PlanQueries' : 'SynthesizeReport'
    made.push({
      id: `in-${branch.id}`, source: from, target: branch.id, animated: branch.status === 'running',
      label: from === 'SynthesizeReport' ? `round ${branch.round}` : undefined,
      sourceHandle: from === 'SynthesizeReport' ? 'again' : undefined,
    })
    made.push({ id: `out-${branch.id}`, source: branch.id, target: 'VerifyCitations', animated: branch.status === 'running' })
  }
  return made
})
const running = computed(() => branches.value.filter((b) => b.status === 'running').length)
</script>

<template>
  <div class="fanout-wrap" data-testid="fanout">
    <p class="muted fanout-summary" data-testid="fanout-summary">
      <template v-if="branches.length">
        {{ branches.length }} branch{{ branches.length === 1 ? '' : 'es' }}
        <template v-if="rounds.length > 1"> in {{ rounds.length }} rounds</template>
        · <span data-testid="fanout-running">{{ running }} running</span>
        · each branch is a research agent with read-only web tools
      </template>
      <template v-else>No branch has started yet. Branches appear here as the plan fans out.</template>
    </p>
    <div class="fanout">
      <VueFlow :key="branches.length" :nodes="nodes" :edges="edges" :nodes-draggable="false"
        :nodes-connectable="false" :zoom-on-scroll="false" :prevent-scrolling="false" :min-zoom="0.3" :max-zoom="1"
        fit-view-on-init>
        <template #node-step="{ data }">
          <Handle type="target" :position="Position.Left" />
          <div class="fan-step" :class="{ active: view.activeNode === data.name, visited: visited.has(data.name) }"
            role="button" tabindex="0" data-testid="fanout-step" :data-node="data.name"
            @click="emit('node', data.name)" @keydown.enter="emit('node', data.name)">
            {{ data.label }}
          </div>
          <Handle type="source" :position="Position.Right" />
          <Handle id="again" type="source" :position="Position.Bottom" />
        </template>
        <template #node-branch="{ data }">
          <Handle type="target" :position="Position.Left" />
          <div class="fan-branch" :class="data.status" role="button" tabindex="0" data-testid="branch-node"
            :data-id="data.id" :data-status="data.status" :data-round="data.round"
            @click="emit('select', data.id)" @keydown.enter="emit('select', data.id)">
            <div class="fan-head">
              <span class="mono">{{ data.id }}</span>
              <span class="fan-status" data-testid="branch-status">
                <q-spinner v-if="data.status === 'running'" size="0.8em" aria-hidden="true" />
                {{ statusText(data.status) }}
              </span>
            </div>
            <div class="fan-question" data-testid="branch-question">{{ data.question }}</div>
            <div class="fan-foot">
              <span data-testid="branch-cost">{{ formatCost(costs[data.id] ?? emptyCost()) }}</span>
              <span class="muted">
                · {{ calls(costs[data.id]) }} call{{ calls(costs[data.id]) === 1 ? '' : 's' }}
                · {{ data.sources }} source{{ data.sources === 1 ? '' : 's' }}
                <template v-if="data.claims !== null"> · {{ data.claims }} claim{{ data.claims === 1 ? '' : 's' }}</template>
              </span>
            </div>
          </div>
          <Handle type="source" :position="Position.Right" />
        </template>
      </VueFlow>
    </div>
  </div>
</template>
