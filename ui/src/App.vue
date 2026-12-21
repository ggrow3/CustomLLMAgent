<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink, RouterView, useRouter } from 'vue-router'
import GuardBar from './components/GuardBar.vue'
import RunControls from './components/RunControls.vue'
import ThreadList from './components/ThreadList.vue'
import LoginPage from './pages/LoginPage.vue'
import { applyTheme, leaveSession, store } from './store'
import { current } from './thread'

const open = computed(() => current.value?.view ?? null)
const disconnected = computed(
  () => !!store.threadsError || (open.value !== null && open.value.everConnected && !open.value.connected),
)

const router = useRouter()
async function leave(): Promise<void> {
  await leaveSession()
  void router.replace('/login')
}

function toggleTheme(): void {
  applyTheme(store.theme === 'dark' ? 'light' : 'dark', true)
}
</script>

<template>
  <div v-if="!store.ready" class="state" data-testid="app-loading">Loading…</div>
  <LoginPage v-else-if="store.signedOut && store.deploy === 'remote'" />
  <div v-else-if="store.signedOut" class="page" data-testid="signed-out">
    <div class="inner">
      <h1>Not signed in</h1>
      <p>
        Open the start link that the server printed in the terminal. It works once; restart the server
        with <span class="mono">agent --ui</span> for a new one.
      </p>
    </div>
  </div>
  <div v-else class="shell">
    <header class="statusbar" data-testid="status-bar">
      <RouterLink to="/" class="brand">Agent</RouterLink>
      <RouterLink to="/models" class="mixchip" data-testid="active-mix"
        :title="open?.detail ? 'The model mix this thread runs on' : 'The model mix a new run gets by default'">
        <span class="k">mix</span><b>{{ (open?.detail ? open.detail.mix : store.mix) ?? '.env endpoint' }}</b>
      </RouterLink>
      <GuardBar v-if="open" :view="open" />
      <span class="spacer" />
      <RunControls v-if="open && current" :handle="current" />
      <RouterLink to="/inbox" data-testid="nav-inbox">
        Inbox
        <q-badge v-if="store.inbox.length" color="negative" rounded data-testid="inbox-count"
          :aria-label="`${store.inbox.length} items waiting on you`">{{ store.inbox.length }}</q-badge>
      </RouterLink>
      <RouterLink to="/models" data-testid="nav-models">Models</RouterLink>
      <RouterLink to="/costs" data-testid="nav-costs">Costs</RouterLink>
      <RouterLink to="/evals" data-testid="nav-evals">Evals</RouterLink>
      <RouterLink to="/memory" data-testid="nav-memory">Memory</RouterLink>
      <RouterLink to="/health" data-testid="nav-health">Health</RouterLink>
      <RouterLink to="/settings" data-testid="nav-settings">Settings</RouterLink>
      <q-btn
        flat
        round
        dense
        :icon="store.theme === 'dark' ? 'light_mode' : 'dark_mode'"
        :aria-label="store.theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'"
        data-testid="theme-toggle"
        @click="toggleTheme"
      />
    </header>
    <q-banner v-if="disconnected" dense class="banner" role="status" data-testid="connection-banner">
      Connection to the server lost. Reconnecting…
    </q-banner>
    <div v-else style="grid-column: 1 / -1" />
    <nav class="threadlist" data-testid="thread-list" aria-label="Threads">
      <ThreadList />
      <!-- Which database holds checkpoints and memory. Out of the status bar, which is full on a run. -->
      <div class="dbfoot">
        <div class="whoami">
          <span v-if="store.deploy === 'remote'" class="mixchip" data-testid="signed-in-user"
            :title="store.admin ? 'Signed in. This user is an admin: it can change model configuration.' : 'Signed in'">
            <span class="k">{{ store.admin ? 'admin' : 'user' }}</span><b>{{ store.user }}</b>
          </span>
          <RouterLink to="/keys" data-testid="nav-keys">API keys</RouterLink>
          <button v-if="store.deploy === 'remote'" type="button" class="linklike" data-testid="sign-out"
            @click="leave">Sign out</button>
        </div>
        <RouterLink v-if="store.database" to="/settings" class="mixchip" data-testid="db-backend"
          :data-backend="store.database.backend"
          :title="store.database.backend === 'postgres'
            ? `Checkpoints and memory are in Postgres at ${store.database.host}:${store.database.port}/${store.database.database}`
            : 'Checkpoints and memory are in agent.sqlite under DATA_DIR'">
          <span class="k">database</span><b>{{ store.database.backend }}</b>
        </RouterLink>
      </div>
    </nav>
    <main class="main" data-testid="run-view"><RouterView :key="$route.path" /></main>
  </div>
</template>
