<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useQuasar } from 'quasar'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import { api, apiText, formatCost, type ApiError, type Cost, type DiffFile, type MixOption } from '../api'
import { refreshThreads } from '../store'
import DiffView from './DiffView.vue'
import ForkTree, { type TreeThread } from './ForkTree.vue'
import type { ThreadHandle } from '../thread'

interface Row {
  checkpoint_id: string
  step: number | null
  next: string[]
  status: string | null
  snapshot_sha: string | null
  cost: Cost
  cost_text: string
  steps: number
  tainted: boolean
  created: string | null
}
interface Detail extends Row {
  state: { status: string | null; plan: unknown; result: string | null; step_count: number; tainted: boolean;
    pending: boolean }
  files: { path: string; size: number }[]
  diff: DiffFile[]
}

const props = defineProps<{ handle: ThreadHandle }>()
const $q = useQuasar()
const route = useRoute()
const router = useRouter()
const view = props.handle.view
const rows = ref<Row[]>([])
const spent = ref('')
const family = ref<TreeThread[]>([])
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')
const detail = ref<Detail | null>(null)
const detailError = ref('')
const fileText = ref<{ path: string; text: string } | null>(null)
const busy = ref(false)
const notice = ref('')
// Fork onto another mix: the same step, replayed on other models. '' keeps this thread's mix.
const mixes = ref<MixOption[]>([])
const forkMix = ref('')
const forked = ref('') // the thread the last fork made
// The threads of this family a comparison can be made with.
const others = computed(() => family.value.filter((t) => t.thread_id !== view.id))

const selected = computed(() => (typeof route.query.checkpoint === 'string' ? route.query.checkpoint : ''))

async function load(): Promise<void> {
  try {
    const [list, tree] = await Promise.all([
      api<{ checkpoints: Row[]; spent: string }>(`/api/threads/${view.id}/checkpoints`),
      api<{ threads: TreeThread[] }>(`/api/threads/${view.id}/tree`),
    ])
    if (!mixes.value.length) {
      mixes.value = (await api<{ mixes: MixOption[] }>('/api/options')).mixes
    }
    rows.value = list.checkpoints
    spent.value = list.spent
    family.value = tree.threads
    state.value = 'ready'
  } catch (cause) {
    error.value = (cause as Error).message
    state.value = 'error'
  }
}

async function loadDetail(): Promise<void> {
  detail.value = null
  fileText.value = null
  detailError.value = ''
  if (!selected.value) return
  try {
    detail.value = await api<Detail>(`/api/threads/${view.id}/checkpoints/${selected.value}`)
  } catch (cause) {
    detailError.value = (cause as Error).message
  }
}

function select(id: string): void {
  void router.replace({ query: { ...route.query, checkpoint: id } })
}

async function openFile(path: string): Promise<void> {
  try {
    const text = await apiText(
      `/api/threads/${view.id}/checkpoints/${selected.value}/file?path=${encodeURIComponent(path)}`)
    fileText.value = { path, text }
  } catch (cause) {
    fileText.value = { path, text: `Could not read the file: ${(cause as Error).message}` }
  }
}

async function act(action: 'rewind' | 'fork'): Promise<void> {
  busy.value = true
  notice.value = ''
  forked.value = ''
  try {
    const onto = action === 'fork' && forkMix.value ? forkMix.value : null
    const result = await api<{ thread_id: string }>(`/api/threads/${view.id}/${action}`, 'POST',
      { checkpoint_id: selected.value, ...(onto ? { mix: onto } : {}) })
    if (action === 'fork') forked.value = result.thread_id
    notice.value = action === 'rewind'
      ? 'Rewound. The files and the run state are back at this checkpoint; money already spent is not given back.'
      : `Forked as thread ${result.thread_id}${onto ? ` on the mix ${onto}` : ''}. The original thread is unchanged.`
    await Promise.all([load(), props.handle.refresh(), refreshThreads()])
  } catch (cause) {
    const guard = (cause as ApiError).body?.guard
    $q.notify({ type: 'negative', timeout: 6000,
      message: `Could not ${action}: ${(cause as Error).message}${guard ? ` (guard: ${guard})` : ''}` })
  } finally {
    busy.value = false
  }
}

function label(row: Row): string {
  if (row.next.length) return `before ${row.next.join(', ')}`
  return row.status === 'done' ? 'end of run' : `ended: ${row.status ?? 'unknown'}`
}
function when(row: Row): string {
  return row.created ? new Date(row.created).toLocaleTimeString() : ''
}

// New checkpoints appear as the run moves from node to node.
const marks = computed(() => view.events.filter((e) => ['node', 'rewind', 'run_end'].includes(e.type)).length)
watch(marks, load)
watch(selected, loadDetail)
onMounted(async () => {
  await load()
  await loadDetail()
})
</script>

<template>
  <div class="pane" data-testid="checkpoints-tab">
    <div v-if="state === 'loading'" class="state" data-testid="checkpoints-loading">Loading checkpoints…</div>
    <div v-else-if="state === 'error'" class="state error" data-testid="checkpoints-error">
      <p>The checkpoints could not be loaded: {{ error }}</p>
      <q-btn outline no-caps dense label="Retry" @click="load" />
    </div>
    <template v-else>
      <p class="muted" style="margin-top: 0">
        Total spent by this thread: <b data-testid="thread-spent">{{ spent }}</b>. A rewind does not reduce it.
      </p>
      <h3>Fork tree</h3>
      <ForkTree :threads="family" :current="view.id" @open="router.push(`/threads/${$event}`)" />
      <div v-if="others.length" class="line" style="margin-top: 0.5rem" data-testid="compare-links">
        <span class="muted">Compare this thread with:</span>
        <RouterLink v-for="other in others" :key="other.thread_id" data-testid="compare-link"
          :to="{ path: '/compare', query: { a: view.id, b: other.thread_id } }">
          <span class="mono">{{ other.thread_id }}</span><template v-if="other.mix"> ({{ other.mix }})</template>
        </RouterLink>
      </div>
      <h3>Checkpoints</h3>
      <div class="cp-layout">
        <q-list bordered separator class="cp-list" data-testid="checkpoint-list">
          <q-item v-if="!rows.length" data-testid="checkpoints-empty">
            <q-item-section class="muted">No checkpoints yet.</q-item-section>
          </q-item>
          <q-item v-for="row in rows" :key="row.checkpoint_id" clickable :active="row.checkpoint_id === selected"
            active-class="thread-open" data-testid="checkpoint" :data-id="row.checkpoint_id"
            @click="select(row.checkpoint_id)">
            <q-item-section>
              <q-item-label>
                Step {{ row.step ?? '–' }} · <span data-testid="checkpoint-label">{{ label(row) }}</span>
              </q-item-label>
              <q-item-label caption>
                <span data-testid="checkpoint-cost">{{ row.cost_text }}</span> ·
                {{ row.cost.tokens_in }} in / {{ row.cost.tokens_out }} out
                <span v-if="row.tainted"> · tainted</span> · {{ when(row) }}
              </q-item-label>
            </q-item-section>
          </q-item>
        </q-list>

        <div class="cp-detail">
          <p v-if="!selected" class="muted" data-testid="checkpoint-none">
            Select a checkpoint to see the run state and the files as they were.
          </p>
          <p v-else-if="detailError" class="state error" style="padding: 0">{{ detailError }}</p>
          <div v-else-if="detail" data-testid="checkpoint-detail">
            <div class="line">
              <q-btn color="primary" unelevated no-caps dense padding="xs md" icon="history" label="Rewind to here"
                :disable="busy || !!view.detail?.active" data-testid="rewind" @click="act('rewind')" />
              <q-btn outline no-caps dense padding="xs md" icon="call_split" label="Fork from here" :disable="busy"
                data-testid="fork" @click="act('fork')" />
              <label v-if="mixes.length" class="line" style="gap: 0.35rem">
                <span class="muted">on mix</span>
                <select v-model="forkMix" class="native" data-testid="fork-mix" :disabled="busy">
                  <option value="">the same mix</option>
                  <option v-for="mix in mixes" :key="mix.value" :value="mix.value" :disabled="!mix.available">
                    {{ mix.label }}{{ mix.free ? ' · free' : mix.paid ? ' · paid' : '' }}{{
                      mix.available ? '' : ' · unavailable' }}
                  </option>
                </select>
              </label>
              <span v-if="view.detail?.active" class="muted">Stop the run to rewind it.</span>
            </div>
            <p v-if="notice" class="muted" role="status" data-testid="checkpoint-notice">
              {{ notice }}
              <RouterLink v-if="forked" data-testid="compare-fork"
                :to="{ path: '/compare', query: { a: view.id, b: forked } }">Compare the two</RouterLink>
            </p>
            <h3>State</h3>
            <dl>
              <dt>Status</dt><dd data-testid="checkpoint-status">{{ detail.state.status }}</dd>
              <dt>Model steps</dt><dd>{{ detail.state.step_count }}</dd>
              <dt>Cost so far</dt><dd>{{ formatCost(detail.cost) }}</dd>
              <dt>Content</dt><dd>{{ detail.state.tainted ? 'tainted' : 'clean' }}</dd>
              <dt>Next</dt><dd>{{ detail.next.join(', ') || 'nothing (ended)' }}</dd>
            </dl>
            <h3>Files as they were</h3>
            <p v-if="!detail.files.length" class="muted" data-testid="checkpoint-no-files">The workspace was empty.</p>
            <q-list v-else dense bordered class="file-list" data-testid="checkpoint-files">
              <q-item v-for="file in detail.files" :key="file.path" clickable data-testid="checkpoint-file"
                @click="openFile(file.path)">
                <q-item-section class="mono">{{ file.path }}</q-item-section>
                <q-item-section side>{{ file.size }} bytes</q-item-section>
              </q-item>
            </q-list>
            <div v-if="fileText" data-testid="checkpoint-file-view">
              <div class="line" style="margin-top: 0.6rem">
                <b class="mono">{{ fileText.path }}</b>
                <q-btn flat dense no-caps padding="none sm" label="Close" @click="fileText = null" />
              </div>
              <pre class="text" data-testid="checkpoint-file-text">{{ fileText.text }}</pre>
            </div>
            <template v-if="detail.diff.length">
              <h3>Changed since the previous snapshot</h3>
              <DiffView :files="detail.diff" />
            </template>
          </div>
        </div>
      </div>
    </template>
  </div>
</template>
