<script setup lang="ts">
import { computed } from 'vue'
import { Position, VueFlow, type Edge, type Node } from '@vue-flow/core'
import '@vue-flow/core/dist/style.css'
import '@vue-flow/core/dist/theme-default.css'

export interface TreeThread {
  thread_id: string
  parent: string | null
  parent_checkpoint: string | null
  task: string | null
  mix?: string | null
}

// The thread's family: its root and every fork, laid out left to right.
const props = defineProps<{ threads: TreeThread[]; current: string }>()
const emit = defineEmits<{ open: [threadId: string] }>()

const nodes = computed<Node[]>(() => {
  const ids = new Set(props.threads.map((t) => t.thread_id))
  const children = (parent: string | null) =>
    props.threads.filter((t) => (parent === null ? !t.parent || !ids.has(t.parent) : t.parent === parent))
  const placed: Node[] = []
  let row = 0
  const place = (thread: TreeThread, depth: number): void => {
    placed.push({
      id: thread.thread_id,
      position: { x: depth * 230, y: row * 64 },
      sourcePosition: Position.Right,
      targetPosition: Position.Left,
      data: { label: (thread.thread_id === props.current ? '● ' : '') + thread.thread_id },
      class: thread.thread_id === props.current ? 'tree-current' : '',
      ariaLabel: `Thread ${thread.thread_id}${thread.parent ? ', forked from ' + thread.parent : ''}`,
    })
    const below = children(thread.thread_id)
    below.forEach((child, index) => {
      if (index > 0) row += 1
      place(child, depth + 1)
    })
  }
  children(null).forEach((top, index) => {
    if (index > 0) row += 1
    place(top, 0)
  })
  return placed
})
const edges = computed<Edge[]>(() =>
  props.threads
    .filter((t) => t.parent)
    .map((t) => ({
      id: `${t.parent}-${t.thread_id}`,
      source: t.parent as string,
      target: t.thread_id,
      label: 'fork',
    })),
)
</script>

<template>
  <div class="tree" data-testid="fork-tree">
    <VueFlow :key="threads.length" :nodes="nodes" :edges="edges" :nodes-draggable="false"
      :nodes-connectable="false" :zoom-on-scroll="false" :prevent-scrolling="false" :min-zoom="0.4" :max-zoom="1"
      fit-view-on-init @node-click="emit('open', $event.node.id)" />
  </div>
</template>
