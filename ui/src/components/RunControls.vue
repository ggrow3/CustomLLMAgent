<script setup lang="ts">
import { computed, ref } from 'vue'
import { useQuasar } from 'quasar'
import { api } from '../api'
import type { ThreadHandle } from '../thread'

const props = defineProps<{ handle: ThreadHandle }>()
const $q = useQuasar()
const busy = ref(false)
const pauseAsked = ref(false)
const detail = computed(() => props.handle.view.detail)
const running = computed(() => !!detail.value?.active)
const resumable = computed(() => {
  const d = detail.value
  return !!d && !d.active && d.next.length > 0 && ['paused', 'stopped'].includes(d.status)
})

async function act(action: 'stop' | 'pause' | 'resume'): Promise<void> {
  busy.value = true
  try {
    await api(`/api/threads/${props.handle.view.id}/${action}`, 'POST', {})
    pauseAsked.value = action === 'pause'
    await props.handle.refresh()
  } catch (error) {
    $q.notify({ type: 'negative', message: `Could not ${action}: ${(error as Error).message}`, timeout: 6000 })
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div class="line" data-testid="run-controls">
    <q-btn v-if="running" outline no-caps dense padding="xs sm" icon="pause" label="Pause"
      :disable="busy || pauseAsked" data-testid="pause" @click="act('pause')" />
    <q-btn v-if="running" color="negative" unelevated no-caps dense padding="xs sm" icon="stop" label="Stop"
      :disable="busy" data-testid="stop" @click="act('stop')" />
    <q-btn v-if="resumable" color="primary" unelevated no-caps dense padding="xs sm" icon="play_arrow"
      label="Resume" :disable="busy" data-testid="resume" @click="act('resume')" />
  </div>
</template>
