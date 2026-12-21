// A measured rate with its sample size and 95% interval (app/refusal.py `rate`).
export interface Rate {
  count: number
  n: number
  rate: number | null
  low: number
  high: number
}

export function percent(value: number | null | undefined): string {
  return value === null || value === undefined ? 'n/a' : `${(value * 100).toFixed(1)}%`
}

export function rateText(rate: Rate | null | undefined): string {
  if (!rate) return 'not enough samples'
  return `${percent(rate.rate)} (n=${rate.n}, 95% ${percent(rate.low)} to ${percent(rate.high)})`
}
