<script setup lang="ts">
import type { DiffFile } from '../api'

// A diff, as text. File content is never rendered as HTML.
defineProps<{ files: DiffFile[]; linkEvents?: boolean }>()
defineEmits<{ open: [eventId: number] }>()

function kind(line: string): string {
  if (line.startsWith('+')) return 'add'
  if (line.startsWith('-')) return 'del'
  return 'ctx'
}
</script>

<template>
  <div class="diff" data-testid="diff">
    <div v-for="file in files" :id="`file-${file.path}`" :key="file.path" class="diff-file" data-testid="diff-file"
      :data-path="file.path">
      <div class="diff-head">
        <b class="mono">{{ file.path }}</b>
        <q-badge outline>{{ file.status }}</q-badge>
        <span class="add">+{{ file.added }}</span>
        <span class="del">−{{ file.removed }}</span>
      </div>
      <p v-if="file.binary" class="muted" style="margin: 0.4rem 0.7rem">Binary file; no text diff.</p>
      <p v-else-if="!file.hunks.length" class="muted" style="margin: 0.4rem 0.7rem">Empty file.</p>
      <div v-for="(hunk, index) in file.hunks" :key="index" class="hunk" data-testid="diff-hunk">
        <div class="hunk-head">
          <span class="mono muted">{{ hunk.header }}</span>
          <q-btn v-if="linkEvents && hunk.event_id" flat no-caps dense padding="none sm" icon="link"
            :label="`event ${hunk.event_id}`" data-testid="hunk-event"
            :aria-label="`Show timeline event ${hunk.event_id}, which made this change`"
            @click="$emit('open', hunk.event_id)" />
        </div>
        <pre class="lines"><span v-for="(line, at) in hunk.lines" :key="at" :class="kind(line)">{{ line }}
</span></pre>
      </div>
    </div>
  </div>
</template>
