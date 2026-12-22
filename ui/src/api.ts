// The one place that talks to the server.

export interface Cost {
  usd: number
  priced_calls: number
  local_calls: number
  unknown_calls: number
  tokens_in: number
  tokens_out: number
  refused?: Cost & { calls: number } // calls whose reply was set aside; already inside the totals
}

export interface Classification {
  verdict: 'none' | 'soft' | 'hard'
  rules: string[]
  reason: string
  weakening: 'not_checked' | 'passed' | 'weakened' | 'not_applicable'
  judge?: string
}

export interface RoleModel { model: string; host: string; rung: number }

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
  // 'question' for an ask_human question (args.refusal is set when it is about a refusal);
  // otherwise what the call does: read, write, shell or memory_write.
  kind?: string
  // `--metacognition full`: what the critic said about this call before it was put to you.
  critic?: { verdict: string; reason: string }
  // Set for a tool of an MCP server. `classified` false: mcp.json does not
  // classify it, so it is held to `write`.
  mcp?: { server: string; name: string; kind: string; classified: boolean }
}

export interface Assessment {
  confidence: number | null
  assumptions: string[]
  unknowns: string[]
}

export interface ResearchBranch {
  id: string
  question: string
  round: number
  status: string // running, done, refused, or the limit that stopped it
  claims: number | null
  sources: number
  searches: number
  unanswered: string | null
  error: string | null
  event_id: number
}
export interface ResearchSource {
  url: string
  title: string
  kind: string | null
  ok: boolean
  status: number | null
  error: string | null
  chars: number | null
  cache: 'hit' | 'fetch' | null
  cited: boolean | null // null until the citation check has run
  branches: string[]
  event_id: number
}
export interface ResearchClaim {
  id: string
  branch: string
  text: string
  url: string
  quote: string
  confidence: number | null
  verified: boolean
  dropped: boolean
  reason: string
  source_event: number | null
}
export interface ResearchView {
  round: number
  web: 'on' | 'off'
  branches: ResearchBranch[]
  sources: ResearchSource[]
  claims: ResearchClaim[]
  checked: boolean
  gaps: string[]
  finished: boolean
}

export function sourceHow(cache: string | null | undefined): string {
  return cache === 'hit' ? 'cache hit' : cache === 'fetch' ? 'fetched' : 'unknown'
}
export function sourceStatus(source: { ok: boolean; status: number | null; error: string | null }): string {
  if (source.ok) return source.status ? `read (HTTP ${source.status})` : 'read'
  return `failed: ${source.error ?? (source.status ? 'HTTP ' + source.status : 'no reason given')}`
}
export function claimState(claim: { verified: boolean; dropped: boolean }): string {
  return claim.dropped ? 'dropped' : claim.verified ? 'verified' : 'not verified'
}

export interface DraftVersion {
  version: number; file: string; words: number; at: number; author: 'writer' | 'user'
  reason: string; critique?: number; note?: string; revises?: number
}
export interface Critique {
  of: number; verdict: 'accept' | 'revise'; critic_verdict: string | null; issues: string[]
  checks: { name: string; ok: boolean; detail: string }[]
  guard: boolean; revision: number; max_revisions: number; note: string | null
}
export interface WritingView {
  style: string | null; outline: string[]; versions: DraftVersion[]; critiques: Critique[]
  revisions: number; max_revisions: number; folder: string; can_revise: boolean
}

export interface ThreadDetail extends ThreadSummary {
  research: ResearchView | null
  writing: WritingView | null
  style: string | null
  from_thread: string | null
  safety: string
  content_policy: string
  tainted: boolean
  taint_sources: { kind: string; ref: string; at: number }[]
  model: string
  host: string
  mix: string | null // the model mix this thread runs on; null: the endpoint from .env
  next: string[]
  pending: PendingCall[]
  limits: {
    max_steps: number; max_tool_retries: number; max_cost_usd: number | null; max_replans: number
    max_reroutes: number
  }
  models: Record<string, RoleModel>
  ladder_size: number
  reroutes: number
  weakening_detection: 'on' | 'off'
  // The level this run's features amount to: off, light, full, or custom.
  metacognition: string
  metacognition_features: Record<string, boolean>
  replans: number
  plan: string[]
  plan_assessment: Assessment | null
  ledger: LedgerEntry[] | null
  expectations: ExpectationTally | null
  retrospective: string | null
  // Follow-ups: the prompts this thread has been given, the current one last.
  turn: number
  turns: ThreadTurn[]
  first_task: string
  can_follow_up: boolean
  result_assessment: Assessment | null
  parent: string | null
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

// The API is versioned (`/api/v1`). Call sites name the route; the version is added here, once.
export function versioned(path: string): string {
  return path.startsWith('/api/') && !path.startsWith('/api/v1/') ? '/api/v1/' + path.slice(5) : path
}

// Called when the server says the session is gone (signed out elsewhere, or expired).
let unauthorized: () => void = () => {}
export function onUnauthorized(handler: () => void): void {
  unauthorized = handler
}

export async function api<T = any>(path: string, method = 'GET', body?: unknown): Promise<T> {
  const headers: Record<string, string> = {}
  if (method !== 'GET') {
    headers['X-CSRF-Token'] = csrf
    headers['Content-Type'] = 'application/json'
  }
  let response: Response
  try {
    response = await fetch(versioned(path), {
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
    if (response.status === 401 && path.startsWith('/api/')) unauthorized()
    throw new ApiError(data.error || `The request failed (HTTP ${response.status}).`, response.status, data)
  }
  return data as T
}

// Which database holds checkpoints and memory. The connection string is never sent.
export interface DatabaseView {
  backend: 'sqlite' | 'postgres'
  file?: string
  host?: string; port?: number; database?: string; user?: string
}

// Where a run's trace opens in the local Phoenix. `trace_url` holds `{trace_id}`.
export interface TelemetryView { enabled: boolean; url: string | null; trace_url: string | null }

// Who is signed in, and how this server is deployed.
export interface Session {
  csrf: string | null
  user: string
  admin: boolean
  via: string
  scopes: string[]
  deploy: 'local' | 'remote'
  auth_mode: 'password' | 'oidc' | null
  mix: string | null
  database?: DatabaseView
  telemetry?: TelemetryView
}

export async function openSession(): Promise<Session> {
  const session = await api<Session>('/api/session')
  csrf = session.csrf ?? ''
  return session
}

// What the sign-in page needs to know before anyone is signed in. Nothing else is open.
export interface AuthInfo { deploy: 'local' | 'remote'; auth_mode: 'password' | 'oidc' | null }
export function authInfo(): Promise<AuthInfo> {
  return api<AuthInfo>('/auth/info')
}
export function signIn(user: string, password: string): Promise<{ user: string }> {
  return api('/auth/login', 'POST', { user, password })
}
export function signOut(): Promise<unknown> {
  return api('/auth/logout', 'POST', {})
}

// An API key, as the server lists it. Its value is not part of this: it exists only in the answer that made it.
export interface ApiKey {
  id: string
  user_id: string
  name: string
  scopes: string[]
  created: number
  revoked: number | null
  last_used: number | null
}

// One metacognition feature a run can switch, with the server's default for it.
export interface MetaFeature {
  id: string
  label: string
  description: string
  default: boolean
  available: boolean // false: this server's graph cannot run it
  extra_calls: boolean // true: it costs model calls of its own
  group: 'level' | 'extra' // level: the server's level switches it; extra: off until a run asks
  requires: string[] // features that must be on for this one to work
  source: { spec: string; code: string[] } // where it comes from in the repository
  research: Paper[] // published work the idea is closest to
}
// One step of a run's path: the node entered, its event, when, and how long it ran (null: still running).
export interface PathStep { name: string; id: number; since: number; ms: number | null }
export function formatTook(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`
  if (ms < 60000) return `${(ms / 1000).toFixed(1)} s`
  return `${Math.floor(ms / 60000)} min ${Math.round((ms % 60000) / 1000)} s`
}
export interface ThreadTurn { turn: number; task: string; status: string; result?: string; steps?: number; current?: boolean }
export interface Paper { title: string; authors: string; year: number; url: string }

// One assumption or unknown of the plan, followed through the run.
export interface LedgerEntry {
  id: string
  kind: 'assumption' | 'unknown'
  text: string
  status: 'open' | 'confirmed' | 'contradicted' | 'resolved'
  note: string
}
// What the executor expected of a tool call, and how the result compared. null: not stated.
export interface Expectation {
  expect: string | null
  tools: string[]
  outcome: 'as expected' | 'surprised' | null
  why: string
}
export interface ExpectationTally {
  calls: number
  stated: number
  as_expected: number
  surprised: number
  items: Expectation[]
}
// A workspace file the run used, and the event where it first did.
export interface FileUsed { path: string; reads: number; searches: number; writes: number; first_event: number }

// A mix a run can be started on, or forked onto.
export interface MixOption {
  value: string
  label: string
  free: boolean
  paid: boolean
  available: boolean
  default: boolean
  error: string | null
}

export interface Estimate {
  estimate: true
  mix: string | null
  mode: string
  paid: boolean
  runs: number
  usd: number | null
  cap: number | null
  text: string
}

// Dollars per million tokens, as mixes.yaml gives them.
export function priceText(priceIn: number | null | undefined, priceOut: number | null | undefined): string {
  if (priceIn === null || priceIn === undefined || priceOut === null || priceOut === undefined) return 'price not set'
  if (priceIn === 0 && priceOut === 0) return 'free'
  return `$${priceIn} in / $${priceOut} out per 1M tokens`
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

// The part of the total that paid for replies that were refused and set aside.
export function formatRefused(refused: { calls: number; usd: number; priced: number; unknown: number }): string {
  if (!refused.calls) return ''
  const calls = `${refused.calls} refused call${refused.calls === 1 ? '' : 's'}`
  if (refused.unknown) return `includes ${calls}: price not set`
  return refused.priced ? `includes ${calls}: $${refused.usd.toFixed(4)}` : `includes ${calls}: local, no charge`
}

export function verdictLabel(verdict: string | undefined): string {
  return { none: 'not a refusal', soft: 'soft refusal', hard: 'hard refusal' }[verdict ?? ''] ?? 'not classified'
}

export function weakeningLabel(state: string | undefined): string {
  return {
    not_checked: 'not checked (no judge model is configured)',
    passed: 'checked by the judge: not weakened',
    weakened: 'checked by the judge: weakened',
    not_applicable: 'not applicable to this reply',
  }[state ?? ''] ?? 'not checked'
}

// In failover mode: which backend answered the call, in words. '' for any other call.
export function backendText(data: Record<string, any>): string {
  if (!('backend' in data)) return ''
  if (!data.backend) return 'the proxy did not say which backend answered'
  const where = `${data.backend} (${data.backend_model} @ ${data.backend_host})`
  return data.failover ? `failover: answered by ${where} instead of ${data.expected_backend}` : `answered by ${where}`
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
    case 'monitor_stop':
      return 'stopped at a question'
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
  critic: 'the critic raised a concern about this step',
  tier: 'the safety tier asks before this kind of action',
  taint: 'untrusted content has entered this thread',
  network: 'the command asks for network access',
  memory: 'it writes to memory',
  monitor: 'the monitor found the run stuck and needs your answer',
}

// Why a call was gated, in words.
export function reasonText(reasons: string[] | null | undefined): string {
  return (reasons ?? []).map((reason) => REASONS[reason] ?? reason).join('; ')
}

export interface TaintSource {
  kind: string
  ref: string
  at?: number
}

export interface InboxItem {
  thread_id: string
  task: string | null
  kind: string
  index: number
  call: PendingCall
  taint_source: TaintSource | null
}

export interface DiffHunk {
  header: string
  new_start: number
  new_count: number
  lines: string[]
  event_id?: number | null
}

export interface DiffFile {
  path: string
  status: string
  binary: boolean
  added: number
  removed: number
  hunks: DiffHunk[]
  event_id?: number | null
}

// Why a call was gated, with the first taint source and when it entered.
export function gateReason(reasons: string[] | null | undefined, source: TaintSource | null | undefined): string {
  let text = reasonText(reasons)
  if ((reasons ?? []).includes('taint') && source) {
    const when = source.at ? ' at ' + new Date(source.at * 1000).toLocaleString() : ''
    text += ` (first source: ${source.kind} ${source.ref}${when})`
  }
  return text
}

// A file as a data: URL, for an <img>. The server sends files as downloads only, and the
// page's content policy allows images from data: URLs, so a picture is shown without the
// file ever being served as a page.
export async function apiDataUrl(path: string, type: string): Promise<string> {
  const response = await fetch(versioned(path), { credentials: 'same-origin' })
  if (!response.ok) throw new ApiError(`The request failed (HTTP ${response.status}).`, response.status)
  const blob = new Blob([await response.arrayBuffer()], { type })
  return await new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(new Error('The file could not be read.'))
    reader.readAsDataURL(blob)
  })
}

export async function apiText(path: string): Promise<string> {
  const response = await fetch(versioned(path), { credentials: 'same-origin' })
  const text = await response.text()
  if (!response.ok) {
    let message = `The request failed (HTTP ${response.status}).`
    try {
      message = JSON.parse(text).error || message
    } catch {
      /* not JSON */
    }
    throw new ApiError(message, response.status)
  }
  return text
}

export function confidenceText(assessment: Assessment | null | undefined): string {
  const value = assessment?.confidence
  return value === null || value === undefined ? 'not given' : value.toFixed(2)
}
