// What the Models page gets from the server (app/modelcontrol.py). No key value is ever in it.
import type { Rate } from './rates'

export interface ProfileView {
  system_variant: string
  sampling: Record<string, string | number | boolean>
  prefill: Record<string, string>
}

export interface ModelEntry {
  name: string
  provider: string
  model: string
  base_url: string
  host: string | null
  is_local: boolean
  api_key_env: string | null
  key: 'present' | 'missing' | 'none'
  context_window: number | null
  supports_tools: boolean
  supports_prefill: boolean
  price_in: number | null
  price_out: number | null
  free: boolean
  zdr: boolean
  hosted_filtering: string
  profile: ProfileView | null
  source: 'shipped' | 'local' | 'changed'
  removable: boolean
  used_by: string[]
  error: string | null
  qualification: {
    prompts: number
    enough: boolean
    refusal: Rate | null
    tool_accuracy: number | null
    hosted_filtering: string | null
  } | null
}

export interface ResolvedRole {
  role: string
  name: string
  model: string
  host: string
  is_local: boolean
  assigned_by: string
  ladder: string[]
}

export interface MixEntry {
  name: string
  description: string
  free: boolean
  hosts: string[]
  roles: Record<string, string>
  ladder: string[]
  escalation: string[]
  available: boolean
  changed: boolean
  active: boolean
  env_roles: Record<string, string>
  resolved: { roles: ResolvedRole[]; dropped: { name: string; reason: string }[] } | null
  error: string | null
}

export interface Guards {
  local_only: boolean
  require_zdr: boolean
  max_cost_usd: number | null
  safety: string
  tiers: string[]
}

export interface ModelsView {
  file: string
  local_file: string
  overridden: boolean
  active_mix: string | null
  slots: string[]
  prefill_roles: string[]
  filtering: string[]
  guards: Guards
  models: ModelEntry[]
  mixes: MixEntry[]
  refusals: { model: string; host: string; role: string; calls: number; none: number; soft: number; hard: number }[]
  qualifying: Record<string, { done: number; total: number }>
  qualify_errors: Record<string, string>
}

export interface AuditRow {
  ts: number
  user: string
  action: string
  detail: Record<string, unknown>
}

// A change the server refused, with the guard it named.
export interface Refusal {
  message: string
  guard: string | null
}
