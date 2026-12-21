<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { api, type DiffFile } from '../api'
import DiffView from './DiffView.vue'
import type { ThreadView } from '../thread'

// Coding result: one combined diff of everything the run changed.
const props = defineProps<{ view: ThreadView }>()
const router = useRouter()
const files = ref<DiffFile[]>([])
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')

let asked = 0
async function load(): Promise<void> {
  const mine = ++asked
  try {
    const result = await api<{ files: DiffFile[] }>(`/api/threads/${props.view.id}/result`)
    if (mine !== asked) return // a newer request is on its way
    files.value = result.files
    state.value = 'ready'
  } catch (cause) {
    if (mine !== asked) return
    error.value = (cause as Error).message
    state.value = 'error'
  }
}
// The diff grows as the run takes snapshots (and shrinks after a rewind).
const marks = computed(() => props.view.events.filter((e) => e.type === 'snapshot' || e.type === 'rewind').length)
watch(marks, load)
onMounted(load)

const totals = computed(() => ({
  added: files.value.reduce((sum, file) => sum + file.added, 0),
  removed: files.value.reduce((sum, file) => sum + file.removed, 0),
}))

function openEvent(id: number): void {
  void router.push({ path: `/threads/${props.view.id}`, query: { event: String(id) } })
}
function scrollTo(path: string): void {
  document.getElementById(`file-${path}`)?.scrollIntoView({ block: 'start' })
}
</script>

<template>
  <div class="pane" data-testid="result-tab">
    <div v-if="state === 'loading'" class="state" data-testid="result-loading">Loading what the run changed…</div>
    <div v-else-if="state === 'error'" class="state error" data-testid="result-error">
      <p>The result could not be loaded: {{ error }}</p>
      <q-btn outline no-caps dense label="Retry" @click="load" />
    </div>
    <div v-else-if="!files.length" class="state" data-testid="result-empty">
      The run has not changed any file in its workspace.
    </div>
    <template v-else>
      <p data-testid="result-summary">
        <b>{{ files.length }} file{{ files.length === 1 ? '' : 's' }} changed</b>
        <span class="add"> +{{ totals.added }}</span> <span class="del">−{{ totals.removed }}</span>
        <span class="muted"> · from the run's first snapshot to its latest</span>
      </p>
      <q-list dense bordered class="file-list" data-testid="result-files">
        <q-item v-for="file in files" :key="file.path" clickable data-testid="result-file" @click="scrollTo(file.path)">
          <q-item-section class="mono">{{ file.path }}</q-item-section>
          <q-item-section side>
            <span><span class="muted">{{ file.status }}</span> <span class="add">+{{ file.added }}</span>
              <span class="del">−{{ file.removed }}</span></span>
          </q-item-section>
        </q-item>
      </q-list>
      <DiffView :files="files" link-events @open="openEvent" />
    </template>
  </div>
</template>
