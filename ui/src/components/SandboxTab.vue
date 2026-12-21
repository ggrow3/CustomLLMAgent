<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import type { ThreadView } from '../thread'

// Commands that ran in the sandbox container, and the one running now.
const props = defineProps<{ view: ThreadView }>()
const TOOLS = ['run_shell', 'run_tests']
const live = ref<HTMLElement | null>(null)

const runs = computed(() => {
  const calls = props.view.events.filter((e) => e.type === 'tool_call' && TOOLS.includes(e.data.tool))
  const results = props.view.events.filter((e) => e.type === 'tool_result' && TOOLS.includes(e.data.tool))
  return calls.map((call) => {
    const index = calls.filter((c) => c.data.tool === call.data.tool && c.id <= call.id).length - 1
    const result = results.filter((r) => r.data.tool === call.data.tool)[index] ?? null
    return { id: call.id, tool: call.data.tool as string, command: String(call.data.args?.command ?? ''),
      network: !!call.data.args?.network, result }
  })
})
// The command in flight is the last one without a result.
const finished = computed(() => runs.value.filter((run) => run.result))

watch(
  () => props.view.shell?.text,
  async () => {
    await nextTick()
    if (live.value) live.value.scrollTop = live.value.scrollHeight
  },
)
</script>

<template>
  <div class="pane" data-testid="sandbox-tab">
    <div v-if="!runs.length && !view.shell" class="state" data-testid="sandbox-empty">
      No command has run in the sandbox yet.
    </div>
    <div v-for="run in finished" :key="run.id" class="shell-run" data-testid="sandbox-run">
      <div class="line">
        <span class="mono prompt">$ {{ run.command }}</span>
        <q-badge v-if="run.network" color="orange-9">network · untrusted output</q-badge>
        <q-badge outline :color="run.result!.data.exit_code === 0 ? 'positive' : 'negative'">
          exit {{ run.result!.data.exit_code }}
        </q-badge>
      </div>
      <pre class="text">{{ run.result!.data.preview }}</pre>
    </div>
    <div v-if="view.shell" class="shell-run live" data-testid="sandbox-live">
      <div class="line">
        <span class="mono prompt" data-testid="sandbox-live-command">$ {{ view.shell.command }}</span>
        <q-badge color="primary">running</q-badge>
      </div>
      <pre ref="live" class="text" data-testid="sandbox-live-output">{{ view.shell.text }}<span class="caret" aria-hidden="true" /></pre>
    </div>
  </div>
</template>
