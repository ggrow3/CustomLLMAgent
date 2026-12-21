// Approval decisions, shared by the thread's panel and the Inbox.
//
// A paused thread is resumed with one decision per pending call, so choices
// are collected here and sent when the last one is made.
import { reactive } from 'vue'
import { api, type PendingCall } from './api'
import { refreshThreads } from './store'

export interface Choice {
  decision: 'approve' | 'reject' | 'edit' | 'answer' | 'stop' | 'accept'
  args?: Record<string, unknown>
  message?: string
  answer?: string
}

export const chosen = reactive<Record<string, Record<string, Choice>>>({})

export function choiceFor(threadId: string, callId: string): Choice | undefined {
  return chosen[threadId]?.[callId]
}

export function choiceLabel(choice: Choice | undefined): string {
  return choice ? { approve: 'approved', reject: 'rejected', edit: 'edited', answer: 'answered', stop: 'stop', accept: 'reply accepted' }[choice.decision] : ''
}

/** Record a choice. Returns true when it completed the set and was sent. */
export async function choose(
  threadId: string,
  calls: PendingCall[],
  callId: string,
  choice: Choice,
): Promise<boolean> {
  chosen[threadId] = { ...(chosen[threadId] ?? {}), [callId]: choice }
  const all = chosen[threadId]
  if (!calls.every((call) => all[call.tool_call_id])) return false
  try {
    const decisions = Object.fromEntries(calls.map((call) => [call.tool_call_id, all[call.tool_call_id]]))
    await api(`/api/threads/${threadId}/approve`, 'POST', { decisions })
  } finally {
    delete chosen[threadId]
  }
  void refreshThreads()
  return true
}
