// The one place that talks to the server.

export interface Cost {
  usd: number
  priced_calls: number
  local_calls: number
  unknown_calls: number
  tokens_in: number
  tokens_out: number
}

export interface ThreadSummary {
  thread_id: string
  task: string | null
  mode: string
  status: string
  active: boolean
  needs_you: boolean
  cost: Cost
  cost_text: string
  created: number
}

export interface PendingCall {
  tool_call_id: string
  tool: string
  args: Record<string, unknown>
  reason: string | null
  reasons: string[]
}

export interface ThreadDetail extends ThreadSummary {
  safety: string
  content_policy: string
  tainted: boolean
  taint_sources: { kind: string; ref: string; at: number }[]
  model: string
  host: string
  next: string[]
  pending: PendingCall[]
  limits: { max_steps: number; max_tool_retries: number; max_cost_usd: number | null }
  steps: number
  result: string | null
  error: string | null
}

export interface AgentEvent {
  id: number
  type: string
  ts: number
  data: Record<string, any>
}

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public body: Record<string, any> = {},
  ) {
    super(message)
  }
}

let csrf = ''

export async function api<T = any>(path: string, method = 'GET', body?: unknown): Promise<T> {
  const headers: Record<string, string> = {}
  if (method !== 'GET') {
    headers['X-CSRF-Token'] = csrf
    headers['Content-Type'] = 'application/json'
  }
  let response: Response
  try {
    response = await fetch(path, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      credentials: 'same-origin',
    })
  } catch {
    throw new ApiError('The server cannot be reached.', 0)
  }
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new ApiError(data.error || `The request failed (HTTP ${response.status}).`, response.status, data)
  }
  return data as T
}

export async function openSession(): Promise<void> {
  const session = await api<{ csrf: string }>('/api/session')
  csrf = session.csrf
}

// The same wording as the command line (app/events.py format_cost).
export function formatCost(cost: Cost): string {
  if (cost.unknown_calls) {
    const note = `${cost.unknown_calls} call(s) with price not set`
    return cost.priced_calls ? `at least $${cost.usd.toFixed(4)} (${note})` : `unknown (${note})`
  }
  if (cost.priced_calls) return `$${cost.usd.toFixed(4)}`
  if (cost.local_calls) return 'local, no charge'
  return 'no charge'
}

export function formatCallCost(data: Record<string, any>): string {
  if (data.cost_state === 'priced') return `$${Number(data.cost_usd ?? 0).toFixed(4)}`
  if (data.cost_state === 'local') return 'local, no charge'
  return 'price not set'
}

export function statusLabel(status: string | null | undefined): string {
  switch (status) {
    case 'running':
      return 'running'
    case 'starting':
      return 'starting'
    case 'awaiting_approval':
      return 'waiting on you'
    case 'paused':
      return 'paused'
    case 'stopped':
      return 'stopped'
    case 'done':
      return 'finished'
    case 'failed':
      return 'failed'
    default:
      return status ? `ended: ${status.replace(/_/g, ' ')}` : 'unknown'
  }
}

export function statusSeverity(status: string | null | undefined): string {
  if (status === 'running' || status === 'starting') return 'info'
  if (status === 'awaiting_approval' || status === 'paused') return 'warn'
  if (status === 'done') return 'success'
  if (status === 'stopped') return 'secondary'
  return 'danger'
}

const REASONS: Record<string, string> = {
  tier: 'the safety tier asks before this kind of action',
  taint: 'untrusted content has entered this thread',
  network: 'the command asks for network access',
  memory: 'it writes to memory',
}

// Why a call was gated, in words.
export function reasonText(reasons: string[] | null | undefined): string {
  return (reasons ?? []).map((reason) => REASONS[reason] ?? reason).join('; ')
}
