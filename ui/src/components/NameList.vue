<script setup lang="ts">
import { computed, ref } from 'vue'

// An ordered list of model names: move up, move down, remove, add.
const props = defineProps<{ modelValue: string[]; choices: string[]; label: string; disabled?: boolean }>()
const emit = defineEmits<{ 'update:modelValue': [value: string[]] }>()
const adding = ref('')
const free = computed(() => props.choices.filter((name) => !props.modelValue.includes(name)))

function move(index: number, by: number): void {
  const next = [...props.modelValue]
  const [item] = next.splice(index, 1)
  next.splice(index + by, 0, item)
  emit('update:modelValue', next)
}
function remove(index: number): void {
  emit('update:modelValue', props.modelValue.filter((_, i) => i !== index))
}
function add(): void {
  if (!adding.value) return
  emit('update:modelValue', [...props.modelValue, adding.value])
  adding.value = ''
}
</script>

<template>
  <div class="namelist">
    <ol v-if="modelValue.length" :aria-label="label">
      <li v-for="(name, index) in modelValue" :key="name" data-testid="name-item" :data-name="name">
        <span class="mono">{{ name }}</span>
        <q-btn flat dense round size="sm" icon="arrow_upward" :disable="disabled || index === 0"
          :aria-label="`Move ${name} up`" data-testid="name-up" @click="move(index, -1)" />
        <q-btn flat dense round size="sm" icon="arrow_downward" :disable="disabled || index === modelValue.length - 1"
          :aria-label="`Move ${name} down`" data-testid="name-down" @click="move(index, 1)" />
        <q-btn flat dense round size="sm" icon="close" :disable="disabled" :aria-label="`Remove ${name}`"
          data-testid="name-remove" @click="remove(index)" />
      </li>
    </ol>
    <p v-else class="muted" style="margin: 0">None.</p>
    <div class="line">
      <select v-model="adding" class="native" :aria-label="`Add a model to the ${label}`" :disabled="disabled"
        data-testid="name-add">
        <option value="">Add a model…</option>
        <option v-for="name in free" :key="name" :value="name">{{ name }}</option>
      </select>
      <q-btn outline dense no-caps padding="xs sm" label="Add" :disable="disabled || !adding" data-testid="name-add-go"
        @click="add" />
    </div>
  </div>
</template>
