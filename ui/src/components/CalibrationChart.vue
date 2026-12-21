<script setup lang="ts">
import { computed, ref } from 'vue'

// Stated confidence against actual success for one model. Each dot is a range
// of stated confidence; the dashed diagonal is where a calibrated model's dots
// would sit. One series, so no legend: the title says what is plotted.
export interface Bucket {
  low: number; high: number; n: number; success: number; mean_confidence: number | null; success_rate: number | null
}
const props = defineProps<{ curve: Bucket[]; name: string }>()

const S = 150
const PAD = { left: 34, right: 14, top: 10, bottom: 32 }
const W = S + PAD.left + PAD.right
const H = S + PAD.top + PAD.bottom
const dots = computed(() => props.curve.filter((b) => b.n > 0 && b.mean_confidence !== null && b.success_rate !== null))
function x(value: number): number {
  return PAD.left + value * S
}
function y(value: number): number {
  return PAD.top + S - value * S
}
const hover = ref<Bucket | null>(null)
function pct(value: number | null): string {
  return value === null ? 'n/a' : `${Math.round(value * 100)}%`
}
</script>

<template>
  <figure class="chart" data-testid="calibration-chart" :data-model="name" :data-dots="dots.length">
    <svg :viewBox="`0 0 ${W} ${H}`" :width="W" :height="H" role="img"
      :aria-label="`Calibration of ${name}: stated confidence against how often it was right`"
      @mouseleave="hover = null">
      <g v-for="tick in [0, 0.5, 1]" :key="tick">
        <line :x1="x(0)" :x2="x(1)" :y1="y(tick)" :y2="y(tick)" class="grid" />
        <text :x="x(0) - 6" :y="y(tick) + 3.5" text-anchor="end" class="tick">{{ pct(tick) }}</text>
        <text v-if="tick" :x="x(tick)" :y="y(0) + 14" text-anchor="middle" class="tick">{{ pct(tick) }}</text>
      </g>
      <line :x1="x(0)" :y1="y(0)" :x2="x(1)" :y2="y(1)" class="ref" />
      <text :x="x(0.5)" :y="H - 3" text-anchor="middle" class="tick">stated confidence</text>
      <g v-for="bucket in dots" :key="bucket.low">
        <circle :cx="x(bucket.mean_confidence ?? 0)" :cy="y(bucket.success_rate ?? 0)" r="5" class="dot s1 ring"
          data-testid="calibration-dot" :data-confidence="bucket.mean_confidence" :data-success="bucket.success_rate" />
        <circle :cx="x(bucket.mean_confidence ?? 0)" :cy="y(bucket.success_rate ?? 0)" r="12" fill="transparent"
          @mouseenter="hover = bucket" />
      </g>
    </svg>
    <figcaption class="muted tip">
      <template v-if="hover">
        Said {{ pct(hover.low) }} to {{ pct(hover.high) }} sure (mean {{ pct(hover.mean_confidence) }}): right
        {{ hover.success }} of {{ hover.n }} times ({{ pct(hover.success_rate) }})
      </template>
      <template v-else>Up: how often it was right. On the dashed line, confidence means what it says.</template>
    </figcaption>
  </figure>
</template>
