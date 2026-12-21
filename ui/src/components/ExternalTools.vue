<script setup lang="ts">
// The database behind checkpoints and memory, and the MCP servers of
// config/mcp.json with each tool's classification. Read-only: both are set
// in files, and neither can be changed from the browser.
import { onMounted, ref } from 'vue'
import { api, type DatabaseView } from '../api'
import { store } from '../store'

interface McpToolRow {
  server: string; name: string; exposed: string; kind: 'read' | 'write'; classified: boolean
  description: string; research: boolean
}
interface McpServerRow {
  name: string; modes: string[]; where: string; status: 'off' | 'failed' | 'connected'; error: string | null
  tools: McpToolRow[]; unknown_tools: string[]
}
interface McpView { file: string; exists: boolean; servers: McpServerRow[] }

const state = ref<'loading' | 'ready' | 'error'>('loading')
const error = ref('')
const mcp = ref<McpView | null>(null)
const database = ref<DatabaseView | null>(store.database)

async function load(): Promise<void> {
  state.value = 'loading'
  try {
    mcp.value = await api<McpView>('/api/mcp')
    database.value = (await api<{ database: DatabaseView }>('/api/session')).database
    state.value = 'ready'
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
    state.value = 'error'
  }
}
function offered(server: McpServerRow, tool: McpToolRow): string {
  const modes = server.modes.filter((mode) => mode !== 'research' || tool.research)
  return modes.length ? modes.join(', ') : 'no mode'
}
onMounted(load)
</script>

<template>
  <section data-testid="external-tools">
    <h2 class="section">Database</h2>
    <div v-if="database" class="dbfacts" data-testid="database" :data-backend="database.backend">
      <dl>
        <dt>Backend</dt>
        <dd data-testid="database-backend">{{ database.backend }}</dd>
        <template v-if="database.backend === 'postgres'">
          <dt>Server</dt>
          <dd class="mono" data-testid="database-where">{{ database.host }}:{{ database.port }}/{{ database.database }}</dd>
          <dt>Holds</dt>
          <dd>checkpoints and the memory store. Run data and snapshots stay on disk under DATA_DIR.</dd>
        </template>
        <template v-else>
          <dt>File</dt>
          <dd class="mono" data-testid="database-where">{{ database.file }}</dd>
        </template>
      </dl>
      <p class="muted">Set with DB_BACKEND and POSTGRES_URI in .env. The password is never shown here.</p>
    </div>

    <h2 class="section">MCP tools</h2>
    <div v-if="state === 'loading'" class="state" data-testid="mcp-loading">Loading…</div>
    <div v-else-if="state === 'error'" class="state error" role="alert" data-testid="mcp-error">
      {{ error }} <button type="button" class="link" @click="load">Try again</button>
    </div>
    <template v-else-if="mcp">
      <p class="muted">
        Servers and classifications come from <span class="mono" data-testid="mcp-file">{{ mcp.file }}</span>.
        A <b>write</b> tool goes through the same approval as a file write. A tool that is not classified there is
        treated as write. Research is offered read tools only. Whatever a server returns is untrusted.
      </p>
      <p v-if="!mcp.servers.length" class="state" data-testid="mcp-empty">
        No MCP server is configured. Add one to mcp.json and restart to use its tools.
      </p>
      <div v-for="server in mcp.servers" :key="server.name" class="card" data-testid="mcp-server"
        :data-name="server.name" :data-status="server.status">
        <h3>
          <span class="mono" data-testid="mcp-server-name">{{ server.name }}</span>
          <q-badge outline class="q-ml-sm" data-testid="mcp-server-status"
            :color="server.status === 'failed' ? 'negative' : server.status === 'connected' ? 'positive' : 'grey'">
            {{ server.status === 'off' ? 'enabled for no mode' : server.status }}
          </q-badge>
        </h3>
        <p class="muted">
          <span class="mono">{{ server.where }}</span> ·
          <span data-testid="mcp-server-modes">modes: {{ server.modes.join(', ') || 'none' }}</span>
        </p>
        <p v-if="server.error" class="state error" style="padding: 0" role="alert" data-testid="mcp-server-error">
          {{ server.error }}
        </p>
        <table v-if="server.tools.length" class="tools" data-testid="mcp-tools">
          <thead><tr><th>Tool</th><th>Classification</th><th>Offered in</th><th>What it says it does</th></tr></thead>
          <tbody>
            <tr v-for="tool in server.tools" :key="tool.exposed" data-testid="mcp-tool" :data-name="tool.name"
              :data-kind="tool.kind" :data-classified="tool.classified">
              <td class="mono">{{ tool.name }}</td>
              <td>
                <span data-testid="mcp-tool-kind">{{ tool.kind }}</span>
                <span v-if="!tool.classified" class="why" data-testid="mcp-tool-unclassified">
                  not classified: treated as write
                </span>
              </td>
              <td data-testid="mcp-tool-modes">{{ offered(server, tool) }}</td>
              <!-- A server's own description: untrusted, shown as text. -->
              <td>{{ tool.description }}</td>
            </tr>
          </tbody>
        </table>
        <p v-if="server.unknown_tools.length" class="muted" data-testid="mcp-unknown-tools">
          Classified in mcp.json but not offered by the server: {{ server.unknown_tools.join(', ') }}
        </p>
      </div>
    </template>
  </section>
</template>

<style scoped>
.dbfacts dl { display: grid; grid-template-columns: 7rem minmax(0, 1fr); gap: 0.3rem 0.8rem; margin: 0.4rem 0; }
.dbfacts dt { color: var(--muted); }
.dbfacts dd { margin: 0; overflow-wrap: anywhere; }
.mono { overflow-wrap: anywhere; }
.tools { width: 100%; border-collapse: collapse; margin-top: 0.5rem; font-size: 13px; }
.tools th, .tools td { text-align: left; padding: 0.35rem 0.8rem 0.35rem 0; vertical-align: top;
  border-top: 1px solid var(--line); }
.tools th { color: var(--muted); font-weight: 600; border-top: 0; }
.tools .why { display: block; }
</style>
