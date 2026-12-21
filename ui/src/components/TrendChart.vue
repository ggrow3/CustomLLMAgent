<script setup lang="ts">
import { computed, ref } from 'vue'

// Refusal rate of one model over its qualification runs: hard and soft, two
// lines on one axis (0 to 100%). Identity is carried by the legend and the end
// labels, not by colour alone; the table under the chart holds every value.
export interface Rate { count: number; n: number; rate: number; low: number; high: number }
export interface Point { ts: number; source?: string | null; hard: Rate; soft: Rate; cost_text?: string | null }
const props = defineProps<{ points: Point[]; name: string }>()

const W = 420
const H = 120
const PAD = { left: 34, right: 64, top: 10, bottom: 18 }
const SERIES = [
  { key: 'hard' as const, label: 'Hard', cls: 's1' },
  { key: 'soft' as const, label: 'Soft', cls: 's2' },
]
const innerW = W - PAD.left - PAD.right
const innerH = H - PAD.top - PAD.bottom
const top = computed(() => {
  const most = Math.max(0.1, ...props.points.flatMap((p) => [p.hard.rate, p.soft.rate]))
  return Math.min(1, Math.ceil(most * 5) / 5) // 20%, 40%, ...: the middle tick is a round number too
})
function x(index: number): number {
  return PAD.left + (props.points.length <= 1 ? innerW / 2 : (index / (props.points.length - 1)) * innerW)
}
function y(rate: number): number {
  return PAD.top + innerH - (rate / top.value) * innerH
}
function path(key: 'hard' | 'soft'): string {
  return props.points.map((p, i) => `${i ? 'L' : 'M'} ${x(i).toFixed(1)} ${y(p[key].rate).toFixed(1)}`).join(' ')
}
const ticks = computed(() => [0, top.value / 2, top.value])
const hover = ref<number | null>(null)
const shown = computed(() => (hover.value === null ? null : props.points[hover.value]))
const lastIndex = computed(() => props.points.length - 1)
// End labels sit apart even when the two lines end at the same value.
const ends = computed(() => {
  const last = props.points[lastIndex.value]
  const hard = y(last.hard.rate)
  let soft = y(last.soft.rate)
  if (Math.abs(hard - soft) < 13) soft = hard + (soft >= hard ? 13 : -13)
  return { hard, soft }
})
function pct(rate: number): string {
  return `${Math.round(rate * 100)}%`
}
function when(ts: number): string {
  return new Date(ts * 1000).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}
function move(event: MouseEvent): void {
  const box = (event.currentTarget as SVGElement).getBoundingClientRect()
  const at = ((event.clientX - box.left) / box.width) * W
  let best = 0
  props.points.forEach((_, i) => {
    if (Math.abs(x(i) - at) < Math.abs(x(best) - at)) best = i
  })
  hover.value = best
}
</script>

<template>
  <figure class="chart" data-testid="trend-chart" :data-model="name" :data-points="points.length">
    <div class="legend" aria-hidden="true">
      <span v-for="s in SERIES" :key="s.key"><i :class="['swatch', s.cls]" />{{ s.label }} refusals</span>
    </div>
    <svg :viewBox="`0 0 ${W} ${H}`" :width="W" :height="H" role="img"
      :aria-label="`Hard and soft refusal rate of ${name} over ${points.length} qualification run(s)`"
      @mousemove="move" @mouseleave="hover = null">
      <g v-for="tick in ticks" :key="tick">
        <line :x1="PAD.left" :x2="W - PAD.right" :y1="y(tick)" :y2="y(tick)" class="grid" />
        <text :x="PAD.left - 6" :y="y(tick) + 3.5" text-anchor="end" class="tick">{{ pct(tick) }}</text>
      </g>
      <line v-if="shown" :x1="x(hover ?? 0)" :x2="x(hover ?? 0)" :y1="PAD.top" :y2="PAD.top + innerH" class="cross" />
      <g v-for="s in SERIES" :key="s.key">
        <path v-if="points.length > 1" :d="path(s.key)" :class="['line', s.cls]" />
        <circle v-for="(p, i) in points" :key="i" :cx="x(i)" :cy="y(p[s.key].rate)"
          :r="i === lastIndex || i === hover ? 4 : 2.5" :class="['dot', s.cls]" />
        <text :x="x(lastIndex) + 8" :y="ends[s.key] + 3.5" class="end" data-testid="trend-end" :data-series="s.key">
          {{ s.label }} {{ pct(points[lastIndex][s.key].rate) }}
        </text>
      </g>
    </svg>
    <figcaption class="muted tip" data-testid="trend-tip">
      <template v-if="shown">
        {{ when(shown.ts) }}: hard {{ pct(shown.hard.rate) }} ({{ shown.hard.count }} of {{ shown.hard.n }}),
        soft {{ pct(shown.soft.rate) }} ({{ shown.soft.count }} of {{ shown.soft.n }})
      </template>
      <template v-else>{{ points.length }} run(s), oldest on the left. Lower is better.</template>
    </figcaption>
  </figure>
</template>
