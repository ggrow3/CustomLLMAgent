<script setup lang="ts">
import { useRouter } from 'vue-router'
import { store } from '../store'

const router = useRouter()
</script>

<template>
  <div class="page" data-testid="home">
    <div class="inner">
      <h1>{{ store.threads.length ? 'Select a run' : 'No runs yet' }}</h1>
      <p class="muted">
        {{ store.threads.length
          ? 'Pick a thread on the left to see its timeline and graph, or start a new one.'
          : 'Start a run to watch it work: live model output, the graph, approvals and cost.' }}
      </p>
      <div class="line">
        <q-btn color="primary" unelevated no-caps icon="add" label="New run" @click="router.push('/new')" />
        <q-btn outline no-caps label="Check health" @click="router.push('/health')" />
      </div>
    </div>
  </div>
</template>
