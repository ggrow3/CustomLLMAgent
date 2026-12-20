<script setup lang="ts">
import { useRouter } from 'vue-router'
import { formatCost, statusLabel } from '../api'
import { refreshThreads, store } from '../store'

const router = useRouter()
</script>

<template>
  <div class="head">
    <q-btn color="primary" unelevated no-caps icon="add" label="New run" class="full-width"
      data-testid="new-run" @click="router.push('/new')" />
  </div>
  <div v-if="store.threadsLoading" class="state" data-testid="threads-loading">Loading threads…</div>
  <div v-else-if="store.threadsError && !store.threads.length" class="state error" data-testid="threads-error">
    <p>The thread list could not be loaded: {{ store.threadsError }}</p>
    <q-btn outline no-caps dense label="Retry" @click="refreshThreads" />
  </div>
  <div v-else-if="!store.threads.length" class="state" data-testid="threads-empty">
    No runs yet. Start one with “New run”.
  </div>
  <q-list v-else separator>
    <q-item
      v-for="thread in store.threads"
      :key="thread.thread_id"
      :to="`/threads/${thread.thread_id}`"
      clickable
      class="thread-item"
      active-class="thread-open"
      data-testid="thread-item"
    >
      <q-item-section>
        <q-item-label class="task" lines="2">{{ thread.task || thread.thread_id }}</q-item-label>
        <q-item-label caption class="meta">
          <span data-testid="thread-mode">{{ thread.mode }}</span>
          <span>·</span>
          <span data-testid="thread-status">{{ statusLabel(thread.status) }}</span>
          <span>·</span>
          <span data-testid="thread-cost">{{ formatCost(thread.cost) }}</span>
          <q-badge v-if="thread.needs_you" class="needs-you" data-testid="needs-you">needs you</q-badge>
        </q-item-label>
      </q-item-section>
    </q-item>
  </q-list>
</template>
