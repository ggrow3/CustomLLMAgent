<script setup lang="ts">
import { computed, reactive, ref } from 'vue'
import { api, ApiError, priceText } from '../api'
import type { ModelEntry, ModelsView, Refusal } from '../models'
import { percent, rateText } from '../rates'

// The endpoint list: add, edit, remove, test, qualify, and the profile of a
// self-hosted model. A key is never typed here: an endpoint names the
// environment variable that holds it, and the page shows only whether it is set.
const props = defineProps<{ view: ModelsView }>()
const emit = defineEmits<{ changed: [view: ModelsView, note: string]; refused: [refusal: Refusal] }>()

interface Form {
  isNew: boolean
  name: string
  provider: string
  base_url: string
  host: string
  model: string
  api_key_env: string
  context_window: string
  price_in: string
  price_out: string
  supports_tools: boolean
  supports_prefill: boolean
  zdr: boolean
  hosted_filtering: string
}
const form = ref<Form | null>(null)
const busy = ref(false)
// The server's question before an endpoint on another machine is saved.
const confirm = ref<{ host: string; message: string } | null>(null)
const tests = reactive<Record<string, { running: boolean; rows: { name: string; ok: boolean; detail: string }[];
  error: string }>>({})

// Offered: the provider every OpenAI-compatible server uses, and the ones mixes.yaml already names.
const PROVIDERS = ['openai_compatible']
const providers = computed(() => {
  const used = props.view.models.map((m) => m.provider)
  return [...new Set([...PROVIDERS, ...used, ...(form.value ? [form.value.provider] : [])])]
})

function text(value: number | null | undefined): string {
  return value === null || value === undefined ? '' : String(value)
}
function add(): void {
  form.value = {
    isNew: true, name: '', provider: 'openai_compatible', base_url: 'http://localhost:11434/v1', host: '',
    model: '', api_key_env: '', context_window: '', price_in: '0', price_out: '0', supports_tools: true,
    supports_prefill: false, zdr: false, hosted_filtering: 'unknown',
  }
}
function edit(entry: ModelEntry): void {
  profile.value = null
  form.value = {
    isNew: false, name: entry.name, provider: entry.provider, base_url: entry.base_url,
    host: entry.base_url ? '' : entry.host ?? '', model: entry.model, api_key_env: entry.api_key_env ?? '',
    context_window: text(entry.context_window), price_in: text(entry.price_in), price_out: text(entry.price_out),
    supports_tools: entry.supports_tools, supports_prefill: entry.supports_prefill, zdr: entry.zdr,
    hosted_filtering: entry.hosted_filtering,
  }
}
function number(value: string): number | null {
  return String(value).trim() === '' ? null : Number(value)
}
function report(cause: unknown): void {
  const error = cause as ApiError
  emit('refused', { message: error.message, guard: error.body?.guard ?? null })
}

async function save(confirmed = false): Promise<void> {
  const f = form.value
  if (!f) return
  busy.value = true
  try {
    const body: Record<string, unknown> = {
      provider: f.provider, base_url: f.base_url.trim() || null, host: f.host.trim() || null, model: f.model,
      api_key_env: f.api_key_env.trim() || null, context_window: number(f.context_window),
      price_in: number(f.price_in), price_out: number(f.price_out), supports_tools: f.supports_tools,
      supports_prefill: f.supports_prefill, zdr: f.zdr, hosted_filtering: f.hosted_filtering,
    }
    if (confirmed) body.confirm_remote = true
    const view = await api<ModelsView>(`/api/models/endpoints/${encodeURIComponent(f.name.trim())}`, 'PUT', body)
    emit('changed', view, `Endpoint ${f.name.trim()} ${f.isNew ? 'added' : 'saved'}.`)
    form.value = null
    confirm.value = null
  } catch (cause) {
    const error = cause as ApiError
    if (error.body?.needs_confirm && !confirmed) {
      confirm.value = { host: error.body.host, message: error.message }
    } else {
      confirm.value = null
      report(cause)
    }
  } finally {
    busy.value = false
  }
}

async function remove(entry: ModelEntry): Promise<void> {
  busy.value = true
  try {
    const view = await api<ModelsView>(`/api/models/endpoints/${encodeURIComponent(entry.name)}`, 'DELETE')
    emit('changed', view, `Endpoint ${entry.name} removed.`)
  } catch (cause) {
    report(cause)
  } finally {
    busy.value = false
  }
}

async function test(entry: ModelEntry): Promise<void> {
  tests[entry.name] = { running: true, rows: [], error: '' }
  try {
    const result = await api<Record<string, { ok: boolean; detail: string }>>(
      `/api/models/endpoints/${encodeURIComponent(entry.name)}/test`, 'POST', {})
    tests[entry.name].rows = Object.entries(result).map(([name, row]) => ({ name: name.replace(/_/g, ' '), ...row }))
  } catch (cause) {
    const error = cause as ApiError
    tests[entry.name].error = error.message + (error.body?.guard ? ` (guard: ${error.body.guard})` : '')
  } finally {
    tests[entry.name].running = false
  }
}

async function qualify(entry: ModelEntry): Promise<void> {
  try {
    await api(`/api/models/endpoints/${encodeURIComponent(entry.name)}/qualify`, 'POST', {})
    emit('changed', await api<ModelsView>('/api/models'), `Qualifying ${entry.name}…`)
  } catch (cause) {
    report(cause)
  }
}
function keyOf(entry: ModelEntry): string {
  return `${entry.host}|${entry.model}`
}

// --- the profile of a self-hosted model (M8) --------------------------------
interface ProfileForm {
  name: string
  supports_prefill: boolean
  system_variant: string
  sampling: { key: string; value: string }[]
  prefill: Record<string, string>
}
const profile = ref<ProfileForm | null>(null)

function openProfile(entry: ModelEntry): void {
  form.value = null
  const now = entry.profile
  profile.value = {
    name: entry.name, supports_prefill: entry.supports_prefill, system_variant: now?.system_variant ?? '',
    sampling: Object.entries(now?.sampling ?? {}).map(([key, value]) => ({ key, value: String(value) })),
    prefill: Object.fromEntries(props.view.prefill_roles.map((role) => [role, now?.prefill?.[role] ?? ''])),
  }
}
// temperature 0.2 is a number, `true` a switch, anything else text.
function parsed(value: string): string | number | boolean {
  const trimmed = value.trim()
  if (trimmed === 'true' || trimmed === 'false') return trimmed === 'true'
  return trimmed !== '' && !Number.isNaN(Number(trimmed)) ? Number(trimmed) : trimmed
}
async function saveProfile(clear = false): Promise<void> {
  const p = profile.value
  if (!p) return
  busy.value = true
  try {
    const body = clear ? null : {
      system_variant: p.system_variant,
      sampling: Object.fromEntries(p.sampling.filter((row) => row.key.trim() && row.value.trim() !== '')
        .map((row) => [row.key.trim(), parsed(row.value)])),
      prefill: p.supports_prefill ? p.prefill : {},
    }
    const view = await api<ModelsView>(`/api/models/endpoints/${encodeURIComponent(p.name)}/profile`, 'PUT',
      { profile: body })
    emit('changed', view, clear ? `Profile of ${p.name} removed.` : `Profile of ${p.name} saved.`)
    profile.value = null
  } catch (cause) {
    report(cause)
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div data-testid="endpoint-manager">
    <div class="line" style="justify-content: space-between">
      <p class="muted" style="margin: 0">
        A key is never entered here. An endpoint names the environment variable that holds its key (set it in
        <span class="mono">.env</span>); this page shows only whether that variable is set.
      </p>
      <q-btn outline no-caps dense padding="xs md" icon="add" label="Add endpoint" data-testid="endpoint-add"
        @click="add" />
    </div>

    <table class="plain" data-testid="endpoint-table">
      <thead>
        <tr><th>Endpoint</th><th>Where</th><th>Key</th><th>Price</th><th>Data handling</th><th>Qualification</th>
          <th><span class="sr-only">Actions</span></th></tr>
      </thead>
      <tbody>
        <template v-for="entry in view.models" :key="entry.name">
          <tr data-testid="endpoint-row" :data-name="entry.name" :data-local="entry.is_local">
            <td>
              <b class="mono">{{ entry.name }}</b>
              <span class="muted mono">{{ entry.model || '(no model set)' }}</span>
              <span v-if="entry.source !== 'shipped'" class="muted" data-testid="endpoint-source">
                {{ entry.source === 'local' ? 'added here' : 'changed here' }}
              </span>
              <span v-if="entry.error" class="muted" role="note" data-testid="endpoint-error">{{ entry.error }}</span>
            </td>
            <td>
              <q-badge :color="entry.is_local ? 'positive' : 'warning'" :text-color="entry.is_local ? 'white' : 'black'"
                data-testid="endpoint-badge">{{ entry.is_local ? 'local' : 'cloud' }}</q-badge>
              <span class="muted mono">{{ entry.host ?? 'no host' }}</span>
            </td>
            <td data-testid="endpoint-key" :data-key="entry.key">
              <template v-if="entry.key === 'none'">not needed</template>
              <template v-else>
                {{ entry.key === 'present' ? 'key present' : 'key missing' }}
                <span class="muted mono">{{ entry.api_key_env }}</span>
              </template>
            </td>
            <td data-testid="endpoint-price">
              {{ priceText(entry.price_in, entry.price_out) }}
              <span class="muted">{{ entry.context_window ?? '?' }} token context</span>
            </td>
            <td>
              <span data-testid="endpoint-zdr">zdr: {{ entry.zdr ? 'yes' : 'no' }}</span>
              <span class="muted" data-testid="endpoint-filtering">hosted filtering: {{ entry.hosted_filtering }}</span>
            </td>
            <td data-testid="endpoint-qualification">
              <template v-if="view.qualifying[keyOf(entry)]">
                qualifying… {{ view.qualifying[keyOf(entry)].done }} of {{ view.qualifying[keyOf(entry)].total }}
              </template>
              <template v-else-if="entry.qualification">
                refusals {{ rateText(entry.qualification.refusal) }}
                <span class="muted">tool calls {{ percent(entry.qualification.tool_accuracy) }} ·
                  {{ entry.qualification.prompts }} prompts</span>
              </template>
              <template v-else>not qualified</template>
              <span v-if="view.qualify_errors[keyOf(entry)]" class="muted" role="alert">
                {{ view.qualify_errors[keyOf(entry)] }}
              </span>
            </td>
            <td>
              <div class="line" style="gap: 0.25rem">
                <q-btn flat dense no-caps padding="none sm" label="Test" :loading="tests[entry.name]?.running"
                  data-testid="endpoint-test" @click="test(entry)" />
                <q-btn flat dense no-caps padding="none sm" label="Qualify"
                  :disable="!!view.qualifying[keyOf(entry)]" data-testid="endpoint-qualify" @click="qualify(entry)" />
                <q-btn flat dense no-caps padding="none sm" label="Edit" data-testid="endpoint-edit"
                  @click="edit(entry)" />
                <q-btn v-if="entry.is_local" flat dense no-caps padding="none sm"
                  :label="entry.profile ? 'Profile (set)' : 'Profile'" data-testid="endpoint-profile"
                  @click="openProfile(entry)" />
                <span v-else class="muted" data-testid="profile-unavailable"
                  title="Profiles (variant, sampling, prefill) are for models you run yourself.">
                  no profile: not self-hosted
                </span>
                <q-btn v-if="entry.removable" flat dense no-caps padding="none sm" color="negative" label="Remove"
                  :disable="busy" data-testid="endpoint-remove" @click="remove(entry)" />
              </div>
            </td>
          </tr>
          <tr v-if="tests[entry.name] && !tests[entry.name].running" data-testid="endpoint-test-result"
            :data-name="entry.name">
            <td colspan="7">
              <span v-if="tests[entry.name].error" role="alert">Not tested: {{ tests[entry.name].error }}</span>
              <span v-for="row in tests[entry.name].rows" :key="row.name" style="margin-right: 1.2rem"
                data-testid="test-row" :data-ok="row.ok">
                <b>{{ row.ok ? '✓' : '✕' }} {{ row.name }}</b>
                <span class="sr-only">{{ row.ok ? 'passed' : 'failed' }}</span>: {{ row.detail }}
              </span>
            </td>
          </tr>
        </template>
      </tbody>
    </table>

    <form v-if="form" class="card" data-testid="endpoint-form" @submit.prevent="save(false)">
      <h3>{{ form.isNew ? 'Add an endpoint' : `Edit ${form.name}` }}</h3>
      <div class="grid2">
        <q-input v-model="form.name" outlined dense label="Name" :disable="!form.isNew"
          hint="Letters, digits, _ . -" data-testid="ep-name" />
        <label class="field">
          <span class="muted">Provider</span>
          <select v-model="form.provider" class="native" data-testid="ep-provider">
            <option v-for="name in providers" :key="name" :value="name">{{ name }}</option>
          </select>
        </label>
        <q-input v-model="form.base_url" outlined dense label="Base URL" data-testid="ep-base-url" />
        <q-input v-model="form.host" outlined dense label="Host (only when there is no base URL)"
          data-testid="ep-host" />
        <q-input v-model="form.model" outlined dense label="Model ID" data-testid="ep-model" />
        <q-input v-model="form.api_key_env" outlined dense label="Key: name of the environment variable"
          hint="For example PROVIDER_API_KEY. Never the key itself." data-testid="ep-key-env" />
        <q-input v-model="form.context_window" outlined dense type="number" label="Context window (tokens)"
          data-testid="ep-window" />
        <label class="field">
          <span class="muted">Hosted filtering</span>
          <select v-model="form.hosted_filtering" class="native" data-testid="ep-filtering">
            <option v-for="name in view.filtering" :key="name" :value="name">{{ name }}</option>
          </select>
        </label>
        <q-input v-model="form.price_in" outlined dense type="number" step="any" label="Price in ($ per 1M tokens)"
          data-testid="ep-price-in" />
        <q-input v-model="form.price_out" outlined dense type="number" step="any"
          label="Price out ($ per 1M tokens)" data-testid="ep-price-out" />
      </div>
      <div class="line">
        <q-checkbox v-model="form.supports_tools" dense label="Supports tool calls" data-testid="ep-tools" />
        <q-checkbox v-model="form.supports_prefill" dense label="Supports prefill" data-testid="ep-prefill" />
        <q-checkbox v-model="form.zdr" dense label="Zero data retention (zdr)" data-testid="ep-zdr" />
      </div>
      <div class="line">
        <q-btn type="submit" color="primary" unelevated no-caps dense padding="xs md" label="Save endpoint"
          :disable="busy || !form.name.trim()" data-testid="ep-save" />
        <q-btn flat no-caps dense label="Cancel" data-testid="ep-cancel" @click="form = null" />
      </div>
    </form>

    <q-dialog :model-value="!!confirm" persistent @update:model-value="confirm = null">
      <q-card class="dialog" role="alertdialog" aria-labelledby="remote-title" data-testid="remote-confirm">
        <q-card-section>
          <h2 id="remote-title">This endpoint is on another machine</h2>
          <p data-testid="remote-confirm-text">{{ confirm?.message }}</p>
          <p class="muted">
            Runs on a mix that uses it send their prompts, and whatever files and web content are in them, to
            <b class="mono">{{ confirm?.host }}</b>. The change is recorded in the audit log.
          </p>
        </q-card-section>
        <q-card-actions align="right">
          <q-btn flat no-caps label="Cancel" data-testid="remote-cancel" @click="confirm = null" />
          <q-btn color="primary" unelevated no-caps :label="`Add ${confirm?.host}`" :disable="busy"
            data-testid="remote-accept" @click="save(true)" />
        </q-card-actions>
      </q-card>
    </q-dialog>

    <form v-if="profile" class="card" data-testid="profile-form" @submit.prevent="saveProfile(false)">
      <h3>Profile of {{ profile.name }}</h3>
      <p class="muted" style="margin-top: 0">
        For a model you run yourself. It is the same in every run, so the system prompt stays stable.
      </p>
      <q-input v-model="profile.system_variant" outlined dense type="textarea" rows="2"
        label="System variant: a neutral role phrasing put before the role instructions"
        data-testid="profile-variant" />
      <div class="subhead">Sampling</div>
      <div v-for="(row, index) in profile.sampling" :key="index" class="line" data-testid="sampling-row">
        <q-input v-model="row.key" outlined dense label="Setting" data-testid="sampling-key" />
        <q-input v-model="row.value" outlined dense label="Value" data-testid="sampling-value" />
        <q-btn flat dense round icon="close" :aria-label="`Remove ${row.key || 'this setting'}`"
          @click="profile.sampling.splice(index, 1)" />
      </div>
      <q-btn flat dense no-caps icon="add" label="Add a sampling setting" data-testid="sampling-add"
        @click="profile.sampling.push({ key: '', value: '' })" />
      <div class="subhead">Prefill</div>
      <p v-if="!profile.supports_prefill" class="muted" style="margin: 0" data-testid="prefill-unsupported">
        This endpoint is not marked as supporting prefill, so none is sent.
      </p>
      <template v-else>
        <q-input v-for="role in view.prefill_roles" :key="role" v-model="profile.prefill[role]" outlined dense
          :label="`Start of the ${role}'s reply`" data-testid="profile-prefill" :data-role="role" />
      </template>
      <div class="line" style="margin-top: 0.6rem">
        <q-btn type="submit" color="primary" unelevated no-caps dense padding="xs md" label="Save profile"
          :disable="busy" data-testid="profile-save" />
        <q-btn outline no-caps dense padding="xs md" label="Remove profile" :disable="busy"
          data-testid="profile-remove" @click="saveProfile(true)" />
        <q-btn flat no-caps dense label="Cancel" @click="profile = null" />
      </div>
    </form>
  </div>
</template>
