// The open thread: its details, its events, and the live connection.
import { reactive, shallowRef } from 'vue'
import { api, type AgentEvent, type Cost, type ThreadDetail } from './api'
import { refreshThreads } from './store'

export interface ThreadView {
  id: string
  detail: ThreadDetail | null
  error: string
  loading: boolean
  events: AgentEvent[]
  lastId: number
  live: Record<string, string> // model call id -> text so far
  liveCall: string | null
  liveRole: string
  connected: boolean
  everConnected: boolean
  activeNode: string | null
  cost: Cost
  taint: { kind: string; ref: string } | null // from the stream, before the node ends
  // The sandbox command that is running now, with its output so far.
  shell: { tool: string; command: string; text: string } | null
}

const REFRESH_ON = new Set([
  'run_start', 'run_end', 'control', 'approval_request', 'approval_decision', 'taint', 'node', 'rewind',
  'monitor', 'ask_human', 'human_answer', 'reroute',
  'branch_start', 'branch_end', 'source', 'verify', 'round', 'report',
  'recall', 'handoff', 'draft', 'critique', 'saved', 'outline',
  'rotation', 'escalation', 'turn',
])

export function emptyCost(): Cost {
  return { usd: 0, priced_calls: 0, local_calls: 0, unknown_calls: 0, tokens_in: 0, tokens_out: 0 }
}

export function openThread(id: string) {
  const view = reactive<ThreadView>({
    id,
    detail: null,
    error: '',
    loading: true,
    events: [],
    lastId: 0,
    live: {},
    liveCall: null,
    liveRole: '',
    connected: false,
    everConnected: false,
    activeNode: null,
    cost: emptyCost(),
    taint: null,
    shell: null,
  })
  let source: EventSource | null = null
  let closed = false
  let retry: number | undefined
  let refreshTimer: number | undefined

  // The stream carries no times. An event is stamped as it arrives, and given the time the
  // server recorded for it at the next refresh, so step durations are the server's.
  let stampedTo = 0
  async function stamp(): Promise<void> {
    const upTo = view.lastId
    if (upTo <= stampedTo) return
    const got = await api<{ events: AgentEvent[] }>(`/api/threads/${id}/events?after=${stampedTo}`)
    const recorded = new Map(got.events.map((e) => [e.id, e.ts]))
    for (const event of view.events) {
      const ts = recorded.get(event.id)
      if (ts !== undefined) event.ts = ts
    }
    stampedTo = Math.max(stampedTo, upTo)
  }

  async function refresh(): Promise<void> {
    try {
      view.detail = await api<ThreadDetail>(`/api/threads/${id}`)
      view.error = ''
      await stamp()
    } catch (error) {
      view.error = (error as Error).message
    } finally {
      view.loading = false
    }
  }

  function refreshSoon(): void {
    window.clearTimeout(refreshTimer)
    refreshTimer = window.setTimeout(() => {
      void refresh()
      void refreshThreads()
    }, 60)
  }

  function accept(type: string, raw: MessageEvent): void {
    const data = JSON.parse(raw.data)
    const eventId = raw.lastEventId ? Number(raw.lastEventId) : 0
    if (type === 'model_start') {
      view.liveCall = data.call
      view.liveRole = data.role
      view.live[data.call] = ''
      return
    }
    if (type === 'model_delta') {
      view.live[data.call] = (view.live[data.call] ?? '') + data.text
      return
    }
    if (type === 'shell_start') {
      view.shell = { tool: data.tool, command: data.command, text: '' }
      return
    }
    if (type === 'shell_output') {
      if (view.shell) view.shell.text += data.text
      return
    }
    if (!eventId || eventId <= view.lastId) return // a duplicate after a reconnect
    view.lastId = eventId
    view.events.push({ id: eventId, type, ts: Date.now() / 1000, data })
    if (type === 'model_call') {
      if (view.liveCall === data.call) view.liveCall = null
      delete view.live[data.call]
      view.cost.tokens_in += data.tokens_in ?? 0
      view.cost.tokens_out += data.tokens_out ?? 0
      view.cost.usd += data.cost_usd ?? 0
      if (data.cost_state === 'priced') view.cost.priced_calls += 1
      else if (data.cost_state === 'local') view.cost.local_calls += 1
      else view.cost.unknown_calls += 1
    }
    if (type === 'taint') {
      // The status bar names a source. A page's URL says more than a search query does.
      const isUrl = (ref: string) => /^https?:/.test(ref)
      if (!view.taint || (!isUrl(view.taint.ref) && isUrl(data.ref))) view.taint = { kind: data.kind, ref: data.ref }
    }
    if (type === 'tool_result' && view.shell && data.tool === view.shell.tool) view.shell = null
    if (type === 'model_error' && view.liveCall === data.call) view.liveCall = null
    if (type === 'node') view.activeNode = data.name
    if (type === 'run_end') {
      view.liveCall = null
      view.shell = null
      if (data.status !== 'awaiting_approval') view.activeNode = null
    }
    if (REFRESH_ON.has(type)) refreshSoon()
  }

  const TYPES = [
    'run_start', 'node', 'model_call', 'tool_call', 'tool_result', 'approval_request',
    'approval_decision', 'taint', 'snapshot', 'rewind', 'fork', 'run_end', 'control',
    'model_start', 'model_delta', 'model_error', 'shell_start', 'shell_output',
    'monitor', 'ask_human', 'human_answer', 'refusal', 'reroute', 'coverage',
    'branch_start', 'branch_end', 'search', 'source', 'verify', 'round', 'report',
    'recall', 'handoff', 'memory', 'lesson', 'outline', 'draft', 'critique', 'saved',
    'backoff', 'rotation', 'escalation', 'blocked', 'critic', 'compaction',
    'expectation', 'ledger', 'retrospective', 'turn',
  ]

  function connect(): void {
    if (closed) return
    source = new EventSource(`/api/v1/threads/${id}/stream?after=${view.lastId}`)
    source.onopen = () => {
      view.connected = true
      view.everConnected = true
    }
    for (const type of TYPES) {
      source.addEventListener(type, (event) => accept(type, event as MessageEvent))
    }
    source.onerror = () => {
      view.connected = false
      source?.close()
      // Reconnect from the last event seen: nothing lost, nothing repeated.
      retry = window.setTimeout(connect, 1000)
    }
  }

  void refresh()
  connect()

  return {
    view,
    refresh,
    close(): void {
      closed = true
      window.clearTimeout(retry)
      window.clearTimeout(refreshTimer)
      source?.close()
    },
  }
}

export type ThreadHandle = ReturnType<typeof openThread>

// The thread open in the run view, for the status bar.
export const current = shallowRef<ThreadHandle | null>(null)
