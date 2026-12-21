<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink, RouterView } from 'vue-router'
import GuardBar from './components/GuardBar.vue'
import RunControls from './components/RunControls.vue'
import ThreadList from './components/ThreadList.vue'
import { applyTheme, store } from './store'
import { current } from './thread'

const open = computed(() => current.value?.view ?? null)
const disconnected = computed(
  () => !!store.threadsError || (open.value !== null && open.value.everConnected && !open.value.connected),
)

function toggleTheme(): void {
  applyTheme(store.theme === 'dark' ? 'light' : 'dark', true)
}
</script>

<template>
  <div v-if="!store.ready" class="state" data-testid="app-loading">Loading…</div>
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
      <div v-if="store.database" class="dbfoot">
        <RouterLink to="/settings" class="mixchip" data-testid="db-backend" :data-backend="store.database.backend"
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
