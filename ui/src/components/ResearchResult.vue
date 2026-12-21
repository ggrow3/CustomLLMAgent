<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { api, claimState, sourceStatus, type ResearchClaim, type ResearchView } from '../api'
import { store } from '../store'
import type { ThreadView } from '../thread'

// A research run's result: the report, each claim linked to its source, and
// what was fetched but not cited (`ui.md` U13).
const props = defineProps<{ view: ThreadView }>()
const route = useRoute()
const router = useRouter()
interface Result { ready: boolean; body: string | null; report: string | null; folder: string; artifacts: string[] }
const result = ref<Result | null>(null)
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')

let asked = 0
async function load(): Promise<void> {
  const mine = ++asked
  try {
    const found = await api<Result>(`/api/threads/${props.view.id}/result`)
    if (mine !== asked) return
    result.value = found
    state.value = 'ready'
  } catch (cause) {
    if (mine !== asked) return
    error.value = (cause as Error).message
    state.value = 'error'
  }
}
const marks = computed(() => props.view.events.filter((e) => e.type === 'report' || e.type === 'rewind').length)
watch(marks, load)
onMounted(load)

const research = computed<ResearchView | null>(() => props.view.detail?.research ?? null)
const kept = computed(() => research.value?.claims.filter((c) => !c.dropped) ?? [])
const dropped = computed(() => research.value?.claims.filter((c) => c.dropped) ?? [])
const uncited = computed(() => research.value?.sources.filter((s) => s.cited === false) ?? [])
const selected = computed(() => Number(route.query.event) || 0)
// The report is the model's text: shown as plain paragraphs, never as HTML.
const paragraphs = computed(() => (result.value?.body ?? '').split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean))

function open(eventId: number | null): void {
  if (!eventId) return
  store.inspectorOpen = true
  void router.replace({ query: { ...route.query, event: String(eventId) } })
}
function confidence(claim: ResearchClaim): string {
  return claim.confidence === null ? 'confidence not given' : `confidence ${claim.confidence.toFixed(2)}`
}
</script>

<template>
  <div class="pane" data-testid="result-tab">
    <div v-if="state === 'loading'" class="state" data-testid="result-loading">Loading the report…</div>
    <div v-else-if="state === 'error'" class="state error" data-testid="result-error">
      <p>The report could not be loaded: {{ error }}</p>
      <q-btn outline no-caps dense label="Retry" @click="load" />
    </div>
    <div v-else-if="!result?.ready || !research" class="state" data-testid="result-empty">
      The report is written when the research ends. Until then, the Sources tab shows what has been read.
    </div>
    <div v-else class="report" data-testid="research-result">
      <p class="muted" data-testid="report-files">
        Saved as <span class="mono">{{ result.artifacts.join(', ') }}</span> in
        <span class="mono">{{ result.folder }}</span>
      </p>
      <p v-if="research.web === 'off'" class="approval" style="margin: 0 0 0.8rem" data-testid="report-no-web">
        Web access was off for this run. Nothing below was checked against a source.
      </p>
      <article class="report-body" data-testid="report-body">
        <p v-for="(text, index) in paragraphs" :key="index">{{ text }}</p>
      </article>

      <h2>Claims</h2>
      <p v-if="!kept.length" class="muted" data-testid="report-no-claims">No claim passed the citation check.</p>
      <ol v-else class="claims" data-testid="report-claims">
        <li v-for="claim in kept" :key="claim.id">
          <div class="claim" :class="{ selected: !!claim.source_event && claim.source_event === selected }"
            :role="claim.source_event ? 'button' : undefined" :tabindex="claim.source_event ? 0 : undefined"
            :aria-label="claim.source_event ? `Open the source of: ${claim.text}` : undefined"
            data-testid="report-claim" :data-state="claimState(claim)"
            @click="open(claim.source_event)" @keydown.enter="open(claim.source_event)">
            <div>{{ claim.text }}</div>
            <div class="claim-meta">
              <q-badge :color="claim.verified ? 'green-8' : 'grey-7'" data-testid="claim-badge">{{ claimState(claim) }}</q-badge>
              <span data-testid="claim-confidence">{{ confidence(claim) }}</span>
              <span v-if="claim.url" class="mono muted" data-testid="claim-source">{{ claim.url }}</span>
              <span v-else class="muted">no source</span>
            </div>
          </div>
        </li>
      </ol>

      <template v-if="dropped.length">
        <h2>Dropped claims</h2>
        <p class="muted">Reported by a research agent and left out of the report, for the reason given.</p>
        <ul class="claims" data-testid="report-dropped">
          <li v-for="claim in dropped" :key="claim.id">
            <div class="claim" :role="claim.source_event ? 'button' : undefined"
              :tabindex="claim.source_event ? 0 : undefined" data-testid="report-claim" data-state="dropped"
              @click="open(claim.source_event)" @keydown.enter="open(claim.source_event)">
              <div>{{ claim.text }}</div>
              <div class="claim-meta">
                <q-badge color="red-9" data-testid="claim-badge">dropped</q-badge>
                <span data-testid="claim-reason">{{ claim.reason }}</span>
                <span data-testid="claim-confidence">{{ confidence(claim) }}</span>
                <span v-if="claim.url" class="mono muted">{{ claim.url }}</span>
              </div>
            </div>
          </li>
        </ul>
      </template>

      <h2>Open gaps</h2>
      <p v-if="!research.gaps.length" class="muted" data-testid="report-no-gaps">None.</p>
      <ul v-else data-testid="report-gaps">
        <li v-for="gap in research.gaps" :key="gap">{{ gap }}</li>
      </ul>

      <h2>Fetched but not cited</h2>
      <p v-if="!uncited.length" class="muted" data-testid="report-no-uncited">Every source that was read is cited.</p>
      <ul v-else class="claims" data-testid="report-uncited">
        <li v-for="source in uncited" :key="source.url">
          <div class="claim" role="button" tabindex="0" data-testid="uncited-source" :data-url="source.url"
            @click="open(source.event_id)" @keydown.enter="open(source.event_id)">
            <div>{{ source.title || '(no title)' }}</div>
            <div class="claim-meta">
              <span class="mono muted">{{ source.url }}</span><span>{{ sourceStatus(source) }}</span>
            </div>
          </div>
        </li>
      </ul>
    </div>
  </div>
</template>
