<script setup lang="ts">
import { computed, ref } from 'vue'
import type { AgentEvent } from '../api'

// How full the model's context was at each model call, and where older turns
// were summarised (`phase-12.md`). Read from the thread's events.
const props = defineProps<{ events: AgentEvent[] }>()

interface Call { id: number; role: string; model: string; tokens: number; window: number; fraction: number }
interface Mark {
  id: number; at: number; before: number; after: number; window: number; messages: number; restored: number
  role: string
}

const THRESHOLD = 0.7
const H = 44
const calls = computed<Call[]>(() =>
  props.events
    .filter((e) => e.type === 'model_call' && e.data.context_window && e.data.role !== 'summariser')
    .map((e) => ({
      id: e.id, role: e.data.role, model: e.data.model, tokens: e.data.context_tokens ?? 0,
      window: e.data.context_window, fraction: Math.min(1, (e.data.context_tokens ?? 0) / e.data.context_window),
    })))
// A summarisation sits before the first call that came after it.
const marks = computed<Mark[]>(() =>
  props.events
    .filter((e) => e.type === 'compaction' && e.data.compacted)
    .map((e) => ({
      id: e.id, at: calls.value.findIndex((c) => c.id > e.id), before: e.data.tokens_before,
      after: e.data.tokens_after, window: e.data.window, messages: e.data.summarised_messages,
      restored: e.data.facts_restored ?? 0, role: e.data.role,
    })))
const last = computed(() => calls.value[calls.value.length - 1] ?? null)
// The plot is as wide as its calls need, within limits, so a short run is not a speck in a wide frame.
const W = computed(() => Math.max(220, Math.min(520, calls.value.length * 10)))
const step = computed(() => Math.min(10, W.value / Math.max(1, calls.value.length)))
const table = ref(false)
const barW = computed(() => Math.max(1, Math.min(6, step.value - 2)))
const hover = ref<number | null>(null)
const shown = computed(() => (hover.value === null ? null : calls.value[hover.value] ?? null))
function x(index: number): number {
  return index * step.value
}
function pct(fraction: number): string {
  return `${Math.round(fraction * 100)}%`
}
function markX(mark: Mark): number {
  return x(mark.at < 0 ? calls.value.length : mark.at) - 1
}
</script>

<template>
  <div v-if="last" class="ctx" data-testid="context-bar" :data-fraction="last.fraction.toFixed(4)"
    :data-summaries="marks.length">
    <div class="ctx-head">
      <span class="muted">Context</span>
      <b data-testid="context-now">{{ pct(last.fraction) }}</b>
      <span class="muted">
        of {{ last.window.toLocaleString() }} tokens at the last call · older turns are summarised past 70%
        <template v-if="marks.length">
          · <span data-testid="context-summaries">summarised {{ marks.length }} time{{ marks.length === 1 ? '' : 's' }}</span>
        </template>
      </span>
    </div>
    <svg class="ctx-plot" :viewBox="`0 -8 ${W + 26} ${H + 10}`" :width="W + 26" :height="H + 10" role="img"
      :aria-label="`Context use per model call. Now ${pct(last.fraction)} of the window. ${marks.length} summarisation(s).`"
      @mouseleave="hover = null">
      <line x1="0" :x2="W" :y1="H" :y2="H" class="ctx-axis" />
      <rect v-for="(call, index) in calls" :key="call.id" :x="x(index)" :y="H - call.fraction * H" :width="barW"
        :height="Math.max(1, call.fraction * H)" rx="1" class="ctx-col" :class="{ on: hover === index }"
        data-testid="context-call" :data-fraction="call.fraction.toFixed(4)" />
      <!-- The line past which older turns are summarised. -->
      <line x1="0" :x2="W" :y1="H - THRESHOLD * H" :y2="H - THRESHOLD * H" class="ctx-limit" />
      <text :x="W + 4" :y="H - THRESHOLD * H + 3.5" class="ctx-label">70%</text>
      <g v-for="mark in marks" :key="mark.id" data-testid="context-marker" :data-before="mark.before"
        :data-after="mark.after">
        <line :x1="markX(mark)" :x2="markX(mark)" y1="-2" :y2="H" class="ctx-mark" />
        <path :d="`M ${markX(mark) - 4} -8 h 8 l -4 6 z`" class="ctx-mark-head" />
        <title>Summarised here: {{ mark.before.toLocaleString() }} to {{ mark.after.toLocaleString() }} tokens</title>
      </g>
      <!-- Hover targets wider than the columns. -->
      <rect v-for="(call, index) in calls" :key="`h${call.id}`" :x="x(index) - 1" y="-8" :width="step" :height="H + 8"
        fill="transparent" data-testid="context-hit" @mouseenter="hover = index" />
    </svg>
    <div class="ctx-tip muted" aria-live="off" data-testid="context-tip">
      <template v-if="shown">
        call {{ (hover ?? 0) + 1 }} · {{ shown.role }} · <span class="mono">{{ shown.model }}</span> ·
        {{ shown.tokens.toLocaleString() }} of {{ shown.window.toLocaleString() }} tokens ({{ pct(shown.fraction) }})
      </template>
      <template v-else>One column per model call, oldest first. ▼ marks a summarisation.</template>
      <button v-if="marks.length" class="ctx-toggle" :aria-expanded="table" data-testid="context-table-toggle"
        @click="table = !table">{{ table ? 'Hide the table' : 'Show as a table' }}</button>
    </div>
    <table v-if="table && marks.length" class="plain numeric ctx-table" data-testid="context-table">
      <thead><tr><th>Before call</th><th>Role</th><th>Tokens before</th><th>Tokens after</th>
        <th>Messages summarised</th><th>Facts restored word for word</th></tr></thead>
      <tbody>
        <tr v-for="mark in marks" :key="mark.id">
          <td>{{ mark.at < 0 ? 'the next one' : mark.at + 1 }}</td><td>{{ mark.role }}</td>
          <td>{{ mark.before.toLocaleString() }}</td><td>{{ mark.after.toLocaleString() }}</td>
          <td>{{ mark.messages }}</td><td>{{ mark.restored }}</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<style scoped>
.ctx { margin-top: 0.4rem; }
.ctx-head { display: flex; gap: 0.4rem; align-items: baseline; flex-wrap: wrap; font-size: 12.5px; }
.ctx-plot { display: block; max-width: 100%; height: auto; margin-top: 0.25rem; overflow: visible; }
.ctx-axis { stroke: var(--line); stroke-width: 1; }
.ctx-col { fill: var(--series-1); }
.ctx-col.on { fill: var(--fg); }
.ctx-limit { stroke: var(--muted); stroke-width: 1.5; stroke-dasharray: 6 4; }
.ctx-label { fill: var(--muted); font-size: 10px; }
.ctx-mark { stroke: var(--fg); stroke-width: 1; }
.ctx-mark-head { fill: var(--fg); }
.ctx-tip { font-size: 12px; min-height: 1.4em; }
.ctx-table { font-size: 12.5px; max-width: 560px; }
.ctx-toggle { background: none; border: 0; padding: 0; margin-left: 0.5rem; font: inherit; color: var(--accent);
  cursor: pointer; text-decoration: underline; }
.ctx-toggle:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
</style>
