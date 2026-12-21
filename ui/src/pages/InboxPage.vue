<script setup lang="ts">
import { reactive, ref } from 'vue'
import { RouterLink } from 'vue-router'
import { gateReason, type InboxItem } from '../api'
import { choiceFor, choiceLabel, choose, type Choice } from '../decisions'
import { disableNotifications, enableNotifications, refreshThreads, store } from '../store'

// Everything waiting on the user, across all threads.
const error = ref('')
const notifyMessage = ref('')
const sending = reactive<Record<string, boolean>>({})
const answers = reactive<Record<string, string>>({})

function sameThread(item: InboxItem): InboxItem[] {
  return store.inbox.filter((other) => other.thread_id === item.thread_id)
}

async function decide(item: InboxItem, choice: Choice): Promise<void> {
  error.value = ''
  sending[item.thread_id] = true
  try {
    await choose(item.thread_id, sameThread(item).map((other) => other.call), item.call.tool_call_id, choice)
    await refreshThreads()
  } catch (cause) {
    error.value = (cause as Error).message
  } finally {
    sending[item.thread_id] = false
  }
}

async function turnOn(): Promise<void> {
  notifyMessage.value = await enableNotifications()
}
</script>

<template>
  <div class="page" data-testid="inbox-page">
    <div class="inner wide">
      <div class="line" style="justify-content: space-between">
        <h1>Inbox</h1>
        <div class="line">
          <span class="muted" data-testid="notify-state">
            Browser notifications are {{ store.notify ? 'on' : 'off' }}
          </span>
          <q-btn v-if="!store.notify" outline no-caps dense padding="xs md" icon="notifications"
            label="Enable notifications" data-testid="notify-enable" @click="turnOn" />
          <q-btn v-else flat no-caps dense padding="xs md" label="Turn off" data-testid="notify-disable"
            @click="disableNotifications" />
        </div>
      </div>
      <p v-if="notifyMessage" class="muted" role="status">{{ notifyMessage }}</p>
      <p class="muted">Everything that is waiting on you, across all threads.</p>
      <p v-if="error" class="state error" style="padding: 0" role="alert" data-testid="inbox-error">{{ error }}</p>
      <div v-if="store.threadsLoading" class="state" data-testid="inbox-loading">Loading…</div>
      <div v-else-if="!store.inbox.length" class="state" data-testid="inbox-empty">Nothing is waiting on you.</div>
      <q-list v-else bordered separator class="inbox" data-testid="inbox-list">
        <q-item v-for="item in store.inbox" :key="item.thread_id + item.call.tool_call_id" data-testid="inbox-item"
          :data-thread="item.thread_id">
          <q-item-section>
            <q-item-label>
              <b>{{ item.kind === 'refusal' ? 'Refusal' : item.kind === 'question' ? 'Question' : item.call.tool }}</b> ·
              <RouterLink :to="`/threads/${item.thread_id}`" data-testid="inbox-thread">
                {{ item.task || item.thread_id }}
              </RouterLink>
              <q-badge v-if="choiceFor(item.thread_id, item.call.tool_call_id)" outline class="q-ml-sm">
                {{ choiceLabel(choiceFor(item.thread_id, item.call.tool_call_id)) }}
              </q-badge>
            </q-item-label>
            <q-item-label caption data-testid="inbox-reason">
              {{ gateReason(item.call.reasons, item.taint_source) }}
            </q-item-label>
            <template v-if="item.kind !== 'approval'">
              <p class="question" data-testid="inbox-question">{{ item.call.args.question }}</p>
              <pre v-if="item.kind === 'refusal'" class="args refused" data-testid="inbox-refusal-text">{{ (item.call.args.refusal as any).text }}</pre>
              <q-input v-model="answers[item.call.tool_call_id]" type="textarea" outlined dense rows="2"
                label="Your answer" data-testid="inbox-answer-text" />
            </template>
            <pre v-else class="args">{{ JSON.stringify(item.call.args, null, 2) }}</pre>
            <p v-if="sameThread(item).length > 1" class="muted" style="margin: 0.3rem 0 0">
              This thread has {{ sameThread(item).length }} pending items; it continues when all are decided.
            </p>
          </q-item-section>
          <q-item-section side top>
            <div v-if="item.kind !== 'approval'" class="line">
              <q-btn color="primary" unelevated no-caps dense padding="xs md" label="Send answer"
                :disable="sending[item.thread_id] || !(answers[item.call.tool_call_id] ?? '').trim()"
                data-testid="inbox-answer-send"
                @click="decide(item, { decision: 'answer', answer: answers[item.call.tool_call_id].trim() })" />
              <q-btn v-if="item.kind === 'refusal'" outline no-caps dense padding="xs md"
                label="Use this reply as it is" :disable="sending[item.thread_id]" data-testid="inbox-answer-accept"
                @click="decide(item, { decision: 'accept' })" />
              <q-btn outline color="negative" no-caps dense padding="xs md" label="Stop the run"
                :disable="sending[item.thread_id]" data-testid="inbox-answer-stop"
                @click="decide(item, { decision: 'stop' })" />
            </div>
            <div v-else class="line">
              <q-btn color="primary" unelevated no-caps dense padding="xs md" label="Approve"
                :disable="sending[item.thread_id]" data-testid="inbox-approve"
                @click="decide(item, { decision: 'approve' })" />
              <q-btn outline color="negative" no-caps dense padding="xs md" label="Reject"
                :disable="sending[item.thread_id]" data-testid="inbox-reject"
                @click="decide(item, { decision: 'reject', message: '' })" />
            </div>
          </q-item-section>
        </q-item>
      </q-list>
    </div>
  </div>
</template>
