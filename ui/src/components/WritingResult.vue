<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { api, type Critique, type DraftVersion, type WritingView } from '../api'
import type { ThreadHandle } from '../thread'

// A writing run's result (`ui.md` U13): the draft, its versions side by side,
// and the critique that led to each revision. The user can edit the draft and
// leave a note; both go to the next revision as the user's own input.
const props = defineProps<{ handle: ThreadHandle }>()
const view = props.handle.view
interface DiffRow { kind: 'same' | 'changed' | 'removed' | 'added'; left: string | null; right: string | null }

const writing = computed<WritingView | null>(() => view.detail?.writing ?? null)
const versions = computed<DraftVersion[]>(() => writing.value?.versions ?? [])
const latest = computed(() => versions.value[versions.value.length - 1]?.version ?? 0)
const picked = ref(0) // 0: follow the latest version
const shown = computed(() => (picked.value && picked.value <= latest.value ? picked.value : latest.value))
const record = computed(() => versions.value.find((v) => v.version === shown.value) ?? null)
const against = ref(0) // the version the shown one is compared with; 0: the one before it
const base = computed(() => {
  if (against.value && against.value !== shown.value && against.value <= latest.value) return against.value
  return record.value?.revises ?? (shown.value > 1 ? shown.value - 1 : 0)
})
const mode = ref<'draft' | 'diff'>('draft')

const text = ref('')
const rows = ref<DiffRow[]>([])
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')
let asked = 0
async function load(): Promise<void> {
  if (!shown.value) return
  const mine = ++asked
  try {
    const found = await api<{ text: string }>(`/api/threads/${view.id}/drafts/v${shown.value}.md`)
    const diff = base.value
      ? await api<{ rows: DiffRow[] }>(`/api/threads/${view.id}/draft-diff?a=${base.value}&b=${shown.value}`)
      : { rows: [] }
    if (mine !== asked) return
    text.value = found.text
    rows.value = diff.rows
    state.value = 'ready'
  } catch (cause) {
    if (mine !== asked) return
    error.value = (cause as Error).message
    state.value = 'error'
  }
}
watch([shown, base], load)
onMounted(load)

// The critique that led to the version shown, and the critique of it.
const critiques = computed<Critique[]>(() => writing.value?.critiques ?? [])
const cause = computed<Critique | null>(() =>
  record.value?.reason === 'critique' && record.value.critique !== undefined
    ? critiques.value[record.value.critique] ?? null : null)
const verdictOf = computed<Critique | null>(
  () => [...critiques.value].reverse().find((c) => c.of === shown.value) ?? null)
const failed = (critique: Critique) => critique.checks.filter((c) => !c.ok).map((c) => c.detail)
const REASONS: Record<string, string> = {
  'first draft': 'first draft', critique: 'revised after the critique', 'user edit': 'edited by you',
  'user note': 'revised from your note',
}

// Editing: the user's own text and note. Trusted input; it does not taint the thread.
const editing = ref(false)
const edited = ref('')
const note = ref('')
const sending = ref(false)
const sendError = ref('')
const canRevise = computed(() => !!writing.value?.can_revise && shown.value === latest.value)
function startEdit(): void {
  edited.value = text.value
  editing.value = true
}
const changed = computed(() => editing.value && edited.value.trim() !== text.value.trim())
async function revise(): Promise<void> {
  sendError.value = ''
  sending.value = true
  try {
    await api(`/api/threads/${view.id}/revise`, 'POST', {
      content: changed.value ? edited.value : null, note: note.value.trim() || null,
    })
    editing.value = false
    note.value = ''
    picked.value = 0
    await props.handle.refresh()
  } catch (cause) {
    sendError.value = (cause as Error).message
  } finally {
    sending.value = false
  }
}
</script>

<template>
  <div class="pane" data-testid="result-tab">
    <div v-if="!versions.length" class="state" data-testid="result-empty">
      No draft yet. The first version appears here when the writer has finished it.
    </div>
    <div v-else class="writing" data-testid="writing-result">
      <div class="writing-bar">
        <div class="versions" role="tablist" aria-label="Draft versions">
          <button v-for="v in versions" :key="v.version" type="button" role="tab" class="version"
            :class="{ on: v.version === shown }" :aria-selected="v.version === shown" data-testid="draft-version"
            :data-version="v.version" :data-author="v.author" @click="picked = v.version; against = 0; editing = false">
            v{{ v.version }}
            <small>{{ v.author === 'user' ? 'you' : 'writer' }} · {{ v.words }} words</small>
          </button>
        </div>
        <q-btn-toggle v-model="mode" dense no-caps unelevated toggle-color="primary" size="sm"
          :options="[{ label: 'Draft', value: 'draft' }, { label: 'Side-by-side diff', value: 'diff', disable: !base }]"
          data-testid="draft-mode" />
      </div>
      <p class="muted" data-testid="draft-meta">
        <b>v{{ shown }}</b> · {{ REASONS[record?.reason ?? ''] ?? record?.reason }} · style
        <span class="mono">{{ writing?.style }}</span> · saved as
        <span class="mono" :title="writing?.folder">{{ record?.file }}</span> in this thread's drafts directory
      </p>

      <section v-if="cause" class="critique" data-testid="draft-critique" :data-of="cause.of">
        <h3>The critique of v{{ cause.of }} that led to this version</h3>
        <ul>
          <li v-for="item in failed(cause)" :key="item" data-testid="critique-check">{{ item }} <small class="muted">(checked in code)</small></li>
          <li v-for="item in cause.issues" :key="item" data-testid="critique-issue">{{ item }}</li>
        </ul>
      </section>
      <section v-else-if="record?.reason === 'user note'" class="critique" data-testid="draft-user-note">
        <h3>Your note that led to this version</h3>
        <p style="white-space: pre-wrap; margin: 0">{{ record.note }}</p>
      </section>

      <div v-if="state === 'loading'" class="state" data-testid="draft-loading">Loading the draft…</div>
      <div v-else-if="state === 'error'" class="state error" data-testid="draft-error">
        <p>The draft could not be loaded: {{ error }}</p>
        <q-btn outline no-caps dense label="Retry" @click="load" />
      </div>
      <template v-else>
        <div v-if="mode === 'diff' && base" class="sbs" data-testid="draft-diff">
          <div class="sbs-head">
            <span>v{{ base }}</span><span>v{{ shown }}</span>
          </div>
          <div v-for="(row, index) in rows" :key="index" class="sbs-row" :class="row.kind" data-testid="diff-row"
            :data-kind="row.kind">
            <div class="sbs-cell left">{{ row.left ?? '' }}</div>
            <div class="sbs-cell right">{{ row.right ?? '' }}</div>
          </div>
        </div>
        <q-input v-else-if="editing" v-model="edited" type="textarea" outlined autogrow class="draft-edit"
          aria-label="Edit the draft" data-testid="draft-editor" />
        <!-- The draft is model output: shown as plain text, never as HTML. -->
        <article v-else class="draft-text" data-testid="draft-text">{{ text }}</article>
      </template>

      <section v-if="verdictOf" class="critique" :class="verdictOf.verdict" data-testid="draft-verdict"
        :data-verdict="verdictOf.verdict">
        <h3>
          Critic on v{{ shown }}:
          {{ verdictOf.verdict === 'accept' ? 'accepted' : 'asked for a revision' }}
          <q-badge v-if="verdictOf.guard" color="orange-9" data-testid="revision-guard">
            revision limit {{ verdictOf.max_revisions }} reached: not revised again
          </q-badge>
        </h3>
        <p v-if="verdictOf.note" class="muted" style="margin: 0">{{ verdictOf.note }}</p>
        <ul v-if="failed(verdictOf).length || verdictOf.issues.length">
          <li v-for="item in failed(verdictOf)" :key="item">{{ item }} <small class="muted">(checked in code)</small></li>
          <li v-for="item in verdictOf.issues" :key="item">{{ item }}</li>
        </ul>
      </section>

      <section class="revise" data-testid="revise-box">
        <h3>Your edit and notes</h3>
        <p class="muted" style="margin: 0">
          What you write here is your own input: it goes to the next revision as it is and does not mark the thread
          as tainted.
        </p>
        <p v-if="!canRevise" class="muted" data-testid="revise-unavailable">
          {{ shown !== latest ? 'Open the latest version to edit it.' : 'Available when the run has saved the draft.' }}
        </p>
        <template v-else>
          <q-input v-model="note" type="textarea" outlined dense rows="2" label="Note for the next revision"
            data-testid="revise-note" />
          <div class="actions">
            <q-btn v-if="!editing" outline no-caps dense padding="xs md" icon="edit" label="Edit the draft"
              data-testid="draft-edit" @click="startEdit(); mode = 'draft'" />
            <q-btn v-else flat no-caps dense padding="xs md" label="Discard my edit" data-testid="draft-edit-cancel"
              @click="editing = false" />
            <q-btn color="primary" unelevated no-caps dense padding="xs md"
              :label="note.trim() ? 'Revise with my input' : 'Save my edit as a new version'"
              :disable="sending || (!changed && !note.trim())" data-testid="revise-send" @click="revise" />
          </div>
          <p v-if="sendError" class="state error" style="padding: 0" role="alert" data-testid="revise-error">
            {{ sendError }}
          </p>
        </template>
      </section>
    </div>
  </div>
</template>
