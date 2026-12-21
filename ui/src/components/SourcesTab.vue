<script setup lang="ts">
import { computed } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { claimState, sourceHow, sourceStatus, type ResearchView } from '../api'
import { store } from '../store'
import type { ThreadView } from '../thread'

// What a research run read, what it claimed, and what is still open.
const props = defineProps<{ view: ThreadView }>()
const route = useRoute()
const router = useRouter()
const research = computed<ResearchView | null>(() => props.view.detail?.research ?? null)
const selected = computed(() => Number(route.query.event) || 0)
const hits = computed(() => research.value?.sources.filter((s) => s.cache === 'hit').length ?? 0)

function open(eventId: number | null): void {
  if (!eventId) return
  store.inspectorOpen = true
  void router.replace({ query: { ...route.query, event: String(eventId) } })
}
function cited(value: boolean | null): string {
  return value === null ? 'not checked yet' : value ? 'cited' : 'not cited'
}
</script>

<template>
  <div v-if="research" class="pane" data-testid="sources-tab">
    <h2 style="margin-top: 0">Sources</h2>
    <p v-if="research.web === 'off'" class="muted" data-testid="sources-no-web">
      Web access is off for this run (<span class="mono">--no-web</span>): nothing was searched or fetched.
    </p>
    <p v-else-if="!research.sources.length" class="state" style="padding: 0" data-testid="sources-empty">
      No page has been read yet.
    </p>
    <template v-else>
      <p class="muted" data-testid="sources-summary">
        {{ research.sources.length }} read · {{ hits }} from the cache · {{ research.sources.length - hits }} fetched.
        Everything read from the web is untrusted. Select a row to see its text.
      </p>
      <table class="plain rows" data-testid="sources-table">
        <thead>
          <tr><th>Source</th><th>Read from</th><th>Cited</th><th>Status</th><th>Branches</th></tr>
        </thead>
        <tbody>
          <tr v-for="source in research.sources" :key="source.url" role="button" tabindex="0"
            :class="{ selected: source.event_id === selected }" data-testid="source-row" :data-url="source.url"
            :data-cache="source.cache" :data-cited="String(source.cited)"
            @click="open(source.event_id)" @keydown.enter="open(source.event_id)">
            <td>
              <span data-testid="source-title">{{ source.title || '(no title)' }}</span>
              <span class="muted mono" data-testid="source-url">{{ source.url }}</span>
            </td>
            <td data-testid="source-cache">{{ sourceHow(source.cache) }}</td>
            <td data-testid="source-cited">{{ cited(source.cited) }}</td>
            <td data-testid="source-status">{{ sourceStatus(source) }}</td>
            <td class="mono">{{ source.branches.join(', ') }}</td>
          </tr>
        </tbody>
      </table>
    </template>

    <h2>Claims</h2>
    <p v-if="!research.checked" class="state" style="padding: 0" data-testid="claims-pending">
      Claims are listed after the citation check.
    </p>
    <p v-else-if="!research.claims.length" class="state" style="padding: 0" data-testid="claims-empty">
      The research agents reported no claims.
    </p>
    <table v-else class="plain rows" data-testid="claims-table">
      <thead>
        <tr><th>Claim</th><th>Check</th><th>Confidence</th><th>Source</th></tr>
      </thead>
      <tbody>
        <tr v-for="claim in research.claims" :key="claim.id" :role="claim.source_event ? 'button' : undefined"
          :tabindex="claim.source_event ? 0 : undefined" data-testid="claim-row" :data-state="claimState(claim)"
          @click="open(claim.source_event)" @keydown.enter="open(claim.source_event)">
          <td>{{ claim.text }}</td>
          <td>
            <span data-testid="claim-state">{{ claimState(claim) }}</span>
            <span class="muted" data-testid="claim-reason">{{ claim.reason }}</span>
          </td>
          <td data-testid="claim-confidence">{{ claim.confidence === null ? 'not given' : claim.confidence.toFixed(2) }}</td>
          <td class="mono">{{ claim.url || 'none' }}</td>
        </tr>
      </tbody>
    </table>

    <h2>Gaps</h2>
    <p v-if="!research.gaps.length" class="muted" data-testid="gaps-empty">
      {{ research.finished ? 'No open gap was reported.' : 'None reported so far.' }}
    </p>
    <ul v-else data-testid="gaps-list">
      <li v-for="gap in research.gaps" :key="gap" data-testid="gap">
        {{ gap }} <span class="muted">· {{ research.finished ? 'open' : 'being researched in another round' }}</span>
      </li>
    </ul>
  </div>
</template>
