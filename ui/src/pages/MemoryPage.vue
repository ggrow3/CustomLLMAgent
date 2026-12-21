<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { RouterLink } from 'vue-router'
import { api } from '../api'

// Long-term memory and lessons (`phase-08.md`): view and delete.
interface Memory {
  id: string; text: string; tainted: boolean; thread_id: string | null; created: number
  taint_source?: { kind: string; ref: string }
}
interface Lesson { id: string; text: string; mode: string; model: string; thread_id: string | null; created: number
  outcome: string | null }
interface Stored {
  memories: Memory[]; lessons: Lesson[]; recall: 'semantic' | 'words'
  embedding: { model: string; host: string | null } | null; stale: number
}
const stored = ref<Stored | null>(null)
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')
const removing = ref('')
const removeError = ref('')

async function load(): Promise<void> {
  try {
    stored.value = await api<Stored>('/api/memory')
    state.value = 'ready'
  } catch (cause) {
    error.value = (cause as Error).message
    state.value = 'error'
  }
}
async function remove(kind: 'memory' | 'lessons', id: string): Promise<void> {
  removeError.value = ''
  removing.value = id
  try {
    await api(`/api/${kind}/${id}`, 'DELETE')
    await load()
  } catch (cause) {
    removeError.value = (cause as Error).message
  } finally {
    removing.value = ''
  }
}
const when = (seconds: number) => new Date(seconds * 1000).toLocaleString()
onMounted(load)
</script>

<template>
  <div class="page" data-testid="memory-page">
    <div class="inner" style="max-width: 860px">
      <h1>Memory</h1>
      <div v-if="state === 'loading'" class="state" data-testid="memory-loading">Loading…</div>
      <div v-else-if="state === 'error'" class="state error" data-testid="memory-error">
        <p>Memory could not be loaded: {{ error }}</p>
        <q-btn outline no-caps dense label="Retry" @click="load" />
      </div>
      <template v-else-if="stored">
        <p class="muted" data-testid="memory-recall">
          <template v-if="stored.embedding">
            Recall is semantic, with <span class="mono">{{ stored.embedding.model }}</span><template
              v-if="stored.embedding.host"> at <span class="mono">{{ stored.embedding.host }}</span></template>.
            <template v-if="stored.stale">
              {{ stored.stale }} stored memory(ies) have no vector from this model yet; they are embedded on the
              next recall.
            </template>
          </template>
          <template v-else>
            No embedding model is set, so recall matches words. Set <span class="mono">EMBED_BASE_URL</span> and
            <span class="mono">EMBED_MODEL</span> in <span class="mono">.env</span> for semantic recall.
          </template>
        </p>
        <p v-if="removeError" class="state error" style="padding: 0" role="alert">{{ removeError }}</p>

        <section data-testid="memory-panel">
          <h2>Memories <span class="muted">· {{ stored.memories.length }}</span></h2>
          <p class="muted" style="margin-top: 0">
            Saved by an agent with <span class="mono">save_memory</span> and recalled in later runs when relevant. A
            memory saved by a thread that had read untrusted content is tainted: recalling it marks the recalling
            thread as tainted too.
          </p>
          <div v-if="!stored.memories.length" class="state" data-testid="memory-empty">
            Nothing is remembered yet. An agent saves a memory when a task asks it to remember something.
          </div>
          <div v-else class="hrows">
            <div v-for="item in stored.memories" :key="item.id" class="mrow" data-testid="memory-item"
              :data-id="item.id" :data-tainted="item.tainted">
              <div>
                <div class="mtext" data-testid="memory-text">{{ item.text }}</div>
                <div class="muted msub">
                  <q-badge v-if="item.tainted" color="orange-9" data-testid="memory-tainted">tainted</q-badge>
                  <span v-if="item.tainted && item.taint_source">
                    saved after untrusted content entered ({{ item.taint_source.kind }}
                    <span class="mono">{{ item.taint_source.ref }}</span>) ·
                  </span>
                  <span class="mono">{{ item.id }}</span> · {{ when(item.created) }}
                  <template v-if="item.thread_id">
                    · from <RouterLink :to="`/threads/${item.thread_id}`">{{ item.thread_id }}</RouterLink>
                  </template>
                </div>
              </div>
              <q-btn flat dense no-caps color="negative" icon="delete" label="Delete"
                :loading="removing === item.id" :aria-label="`Delete memory ${item.id}`" data-testid="memory-delete"
                @click="remove('memory', item.id)" />
            </div>
          </div>
        </section>

        <section data-testid="lessons-panel" style="margin-top: 1.6rem">
          <h2>Lessons <span class="muted">· {{ stored.lessons.length }}</span></h2>
          <p class="muted" style="margin-top: 0">
            Written after a run that did not go straight through, from run facts only (counts, statuses and the
            monitor's decisions), and recalled by later runs in the same mode. Lessons are about process: one that
            says to avoid or decline a subject is rejected and never stored.
          </p>
          <div v-if="!stored.lessons.length" class="state" data-testid="lessons-empty">
            No lesson yet. One is written when a run fails its tests, replans, is rerouted or hits a revision limit.
          </div>
          <div v-else class="hrows">
            <div v-for="item in stored.lessons" :key="item.id" class="mrow" data-testid="lesson-item"
              :data-id="item.id">
              <div>
                <div class="mtext" data-testid="lesson-text">{{ item.text }}</div>
                <div class="muted msub">
                  <b data-testid="lesson-mode">{{ item.mode }}</b> · <span class="mono">{{ item.model }}</span> ·
                  <span class="mono">{{ item.id }}</span> · {{ when(item.created) }}
                  <template v-if="item.thread_id">
                    · from <RouterLink :to="`/threads/${item.thread_id}`">{{ item.thread_id }}</RouterLink>
                  </template>
                </div>
              </div>
              <q-btn flat dense no-caps color="negative" icon="delete" label="Delete"
                :loading="removing === item.id" :aria-label="`Delete lesson ${item.id}`" data-testid="lesson-delete"
                @click="remove('lessons', item.id)" />
            </div>
          </div>
        </section>
      </template>
    </div>
  </div>
</template>
