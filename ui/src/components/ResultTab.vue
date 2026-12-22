<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { api, apiDataUrl, statusLabel, type DiffFile } from '../api'
import DiffView from './DiffView.vue'
import type { ThreadView } from '../thread'

// Coding result: one combined diff of everything the run changed.
const props = defineProps<{ view: ThreadView }>()
// The prompts before the current one, on a thread that has had follow-ups.
const earlier = computed(() => (props.view.detail?.turns ?? []).filter((t) => !t.current))
const router = useRouter()
const files = ref<DiffFile[]>([])
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')

// Pictures the run saved in its workspace. The sandbox has no screen, so a file is how a
// run shows a drawing or a chart.
interface Picture { path: string; size: number; url: string; href: string }
const IMAGE_TYPES: Record<string, string> = {
  png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', gif: 'image/gif', webp: 'image/webp',
  svg: 'image/svg+xml',
}
const MAX_PICTURES = 12
const MAX_PICTURE_BYTES = 5 * 1024 * 1024
const pictures = ref<Picture[]>([])
const skipped = ref(0) // pictures not shown: over the count or the size
function sizeText(bytes: number): string {
  return bytes < 1024 ? `${bytes} B` : bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KB`
    : `${(bytes / 1024 / 1024).toFixed(1)} MB`
}
async function loadPictures(mine: number): Promise<void> {
  try {
    const listed = await api<{ artifacts: { kind: string; path: string; size: number }[] }>(
      `/api/threads/${props.view.id}/artifacts`)
    const images = listed.artifacts.filter((file) => file.kind === 'workspace'
      && (file.path.split('.').pop() ?? '').toLowerCase() in IMAGE_TYPES)
    const shown = images.filter((file) => file.size <= MAX_PICTURE_BYTES).slice(0, MAX_PICTURES)
    const found: Picture[] = []
    for (const file of shown) {
      const href = `/api/threads/${props.view.id}/artifacts/workspace/${file.path.split('/').map(encodeURIComponent).join('/')}`
      const type = IMAGE_TYPES[(file.path.split('.').pop() ?? '').toLowerCase()]
      found.push({ path: file.path, size: file.size, url: await apiDataUrl(href, type), href: href.replace('/api/', '/api/v1/') })
    }
    if (mine !== asked) return
    pictures.value = found
    skipped.value = images.length - found.length
  } catch {
    if (mine === asked) pictures.value = [] // the diff is still worth showing
  }
}

let asked = 0
async function load(): Promise<void> {
  const mine = ++asked
  try {
    const result = await api<{ files: DiffFile[] }>(`/api/threads/${props.view.id}/result`)
    if (mine !== asked) return // a newer request is on its way
    files.value = result.files
    await loadPictures(mine)
    if (mine !== asked) return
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
    <section v-if="state === 'ready' && earlier.length" class="retro" aria-label="Earlier prompts"
      data-testid="result-turns">
      <h2>Earlier prompts on this thread</h2>
      <p class="muted">The files below are everything the thread has changed, across all its prompts.</p>
      <ol>
        <li v-for="turn in earlier" :key="turn.turn" data-testid="result-turn">
          <b>{{ turn.task }}</b> <span class="muted">· {{ statusLabel(turn.status) }}</span>
          <pre v-if="turn.result">{{ turn.result }}</pre>
        </li>
      </ol>
    </section>
    <section v-if="state === 'ready' && view.detail?.retrospective" class="retro" aria-label="Retrospective"
      data-testid="result-retrospective">
      <h2>Retrospective</h2>
      <p class="muted">Written by the model from the run's counts and decisions, after the run ended.</p>
      <pre>{{ view.detail.retrospective }}</pre>
    </section>
    <div v-if="state === 'ready' && !files.length && !pictures.length" class="state" data-testid="result-empty">
      The run has not changed any file in its workspace.
    </div>
    <template v-else-if="state === 'ready'">
      <section v-if="pictures.length" class="pictures" data-testid="result-pictures" aria-label="Pictures">
        <h2>Pictures</h2>
        <p class="muted" style="margin-top: 0">
          Image files in the run's workspace.
          <span v-if="skipped" data-testid="pictures-skipped">
            {{ skipped }} more not shown (over {{ MAX_PICTURES }} files or {{ sizeText(MAX_PICTURE_BYTES) }} each).
          </span>
        </p>
        <div class="picture-grid">
          <figure v-for="picture in pictures" :key="picture.path" class="picture" data-testid="result-picture"
            :data-path="picture.path">
            <img :src="picture.url" :alt="`${picture.path}, an image the run saved`" />
            <figcaption>
              <span class="mono">{{ picture.path }}</span>
              <span class="muted"> · {{ sizeText(picture.size) }} · </span>
              <a :href="picture.href" :download="picture.path.split('/').pop()">Download</a>
            </figcaption>
          </figure>
        </div>
      </section>
      <p v-if="files.length" data-testid="result-summary">
        <b>{{ files.length }} file{{ files.length === 1 ? '' : 's' }} changed</b>
        <span class="add"> +{{ totals.added }}</span> <span class="del">−{{ totals.removed }}</span>
        <span class="muted"> · from the run's first snapshot to its latest</span>
      </p>
      <q-list v-if="files.length" dense bordered class="file-list" data-testid="result-files">
        <q-item v-for="file in files" :key="file.path" clickable data-testid="result-file" @click="scrollTo(file.path)">
          <q-item-section class="mono">{{ file.path }}</q-item-section>
          <q-item-section side>
            <span><span class="muted">{{ file.status }}</span> <span class="add">+{{ file.added }}</span>
              <span class="del">−{{ file.removed }}</span></span>
          </q-item-section>
        </q-item>
      </q-list>
      <DiffView v-if="files.length" :files="files" link-events @open="openEvent" />
    </template>
  </div>
</template>
