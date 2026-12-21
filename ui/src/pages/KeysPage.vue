<script setup lang="ts">
import { computed, onMounted, reactive, ref } from 'vue'
import { api, type ApiKey } from '../api'
import { store } from '../store'

// API key management (`deployment-and-api.md` R2): create, scope, revoke. A
// key's value is in the answer that creates it and nowhere after: the server
// keeps a hash.
const SCOPES: { value: string; label: string; what: string }[] = [
  { value: 'read', label: 'read', what: 'See threads, events, results, artifacts and costs.' },
  { value: 'run', label: 'run', what: 'Start, pause, stop, rewind and fork runs.' },
  { value: 'approve', label: 'approve', what: 'Answer approval requests.' },
  { value: 'admin', label: 'admin', what: 'Change model configuration. Guards can still only be tightened.' },
]

const keys = ref<ApiKey[]>([])
const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')
const form = reactive({ name: '', scopes: ['read'] as string[] })
const formError = ref('')
const busy = ref(false)
// The one time a value is on screen: right after its key was made.
const made = ref<{ key: ApiKey; value: string } | null>(null)
const copied = ref(false)
const revoking = ref<ApiKey | null>(null)

const offered = computed(() => SCOPES.filter((scope) => scope.value !== 'admin' || store.admin))

async function load(): Promise<void> {
  try {
    keys.value = (await api<{ keys: ApiKey[] }>('/api/keys')).keys
    state.value = 'ready'
  } catch (cause) {
    error.value = (cause as Error).message
    state.value = 'error'
  }
}
async function create(): Promise<void> {
  formError.value = ''
  if (!form.name.trim()) {
    formError.value = 'Give the key a name, so you can tell it from the others later.'
    return
  }
  if (!form.scopes.length) {
    formError.value = 'Choose at least one scope.'
    return
  }
  busy.value = true
  try {
    made.value = await api<{ key: ApiKey; value: string }>('/api/keys', 'POST',
      { name: form.name.trim(), scopes: form.scopes })
    copied.value = false
    form.name = ''
    form.scopes = ['read']
    await load()
  } catch (cause) {
    formError.value = (cause as Error).message
  } finally {
    busy.value = false
  }
}
async function copy(): Promise<void> {
  if (!made.value) return
  try {
    await navigator.clipboard.writeText(made.value.value)
    copied.value = true
  } catch {
    copied.value = false
  }
}
async function revoke(): Promise<void> {
  const key = revoking.value
  if (!key) return
  try {
    await api(`/api/keys/${encodeURIComponent(key.id)}`, 'DELETE')
    if (made.value?.key.id === key.id) made.value = null
    await load()
  } catch (cause) {
    error.value = (cause as Error).message
  } finally {
    revoking.value = null
  }
}
function when(ts: number | null): string {
  return ts ? new Date(ts * 1000).toLocaleString() : 'never'
}

onMounted(load)
</script>

<template>
  <div class="page" data-testid="keys-page">
    <div class="inner wide">
      <h1>API keys</h1>
      <p class="muted">
        A key lets a program use the API at <span class="mono">/api/v1</span> as you
        <template v-if="store.user"> (<b>{{ store.user }}</b>)</template>: it sees and changes only your threads.
        Send it as <span class="mono">Authorization: Bearer &lt;key&gt;</span>. The route list is at
        <a href="/api/v1/openapi.json" target="_blank" rel="noopener">/api/v1/openapi.json</a>.
      </p>

      <div v-if="made" class="keyvalue" role="status" data-testid="key-created">
        <b>Key "{{ made.key.name }}" created. Copy its value now: it is not shown again.</b>
        <code data-testid="key-value">{{ made.value }}</code>
        <div class="line">
          <q-btn outline no-caps dense :label="copied ? 'Copied' : 'Copy'" data-testid="key-copy" @click="copy" />
          <q-btn flat no-caps dense label="I have saved it" data-testid="key-dismiss" @click="made = null" />
        </div>
      </div>

      <h2 class="section">Create a key</h2>
      <form data-testid="key-form" @submit.prevent="create">
        <label class="line">
          <span class="muted">Name</span>
          <input v-model="form.name" class="native wide" style="min-width: 22rem" maxlength="80" placeholder="what will use it, e.g. nightly build"
            data-testid="key-name" />
        </label>
        <div class="scopes" role="group" aria-label="Scopes">
          <label v-for="scope in offered" :key="scope.value" :title="scope.what">
            <input v-model="form.scopes" type="checkbox" :value="scope.value" :data-testid="`key-scope-${scope.value}`" />
            <span><b>{{ scope.label }}</b> <span class="muted">{{ scope.what }}</span></span>
          </label>
        </div>
        <p v-if="!store.admin" class="muted" data-testid="key-admin-note">
          The admin scope is for admin users, so it is not offered here.
        </p>
        <p v-if="formError" class="state error" role="alert" data-testid="key-form-error">{{ formError }}</p>
        <q-btn type="submit" color="primary" no-caps unelevated dense label="Create key" :loading="busy"
          data-testid="key-create" />
      </form>

      <h2 class="section">Your keys</h2>
      <div v-if="state === 'loading'" class="state" data-testid="keys-loading">Loading the keys…</div>
      <div v-else-if="state === 'error'" class="state error" data-testid="keys-error">
        <p>The keys could not be loaded: {{ error }}</p>
        <q-btn outline no-caps dense label="Retry" @click="load" />
      </div>
      <p v-else-if="!keys.length" class="muted" data-testid="keys-empty">No key yet.</p>
      <table v-else class="plain" data-testid="keys-table">
        <thead><tr><th>Name</th><th>Scopes</th><th>Created</th><th>Last used</th><th>Status</th><th /></tr></thead>
        <tbody>
          <tr v-for="key in keys" :key="key.id" data-testid="key-row" :data-key="key.id"
            :data-revoked="key.revoked ? 'yes' : 'no'">
            <td>{{ key.name }}<span class="muted mono">{{ key.id }}</span></td>
            <td data-testid="key-scopes">{{ key.scopes.join(', ') }}</td>
            <td>{{ when(key.created) }}</td>
            <td>{{ when(key.last_used) }}</td>
            <td data-testid="key-status">{{ key.revoked ? `revoked ${when(key.revoked)}` : 'active' }}</td>
            <td>
              <q-btn v-if="!key.revoked" outline no-caps dense color="negative" label="Revoke" data-testid="key-revoke"
                @click="revoking = key" />
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <q-dialog :model-value="revoking !== null" @update:model-value="revoking = null">
      <q-card class="dialog" role="alertdialog" aria-labelledby="revoke-title" data-testid="revoke-confirm">
        <q-card-section>
          <h2 id="revoke-title">Revoke "{{ revoking?.name }}"?</h2>
          <p>Whatever uses this key stops working at once. A revoked key cannot be turned back on.</p>
        </q-card-section>
        <q-card-actions align="right">
          <q-btn flat no-caps label="Keep it" data-testid="revoke-cancel" @click="revoking = null" />
          <q-btn unelevated no-caps color="negative" label="Revoke" data-testid="revoke-yes" @click="revoke" />
        </q-card-actions>
      </q-card>
    </q-dialog>
  </div>
</template>
