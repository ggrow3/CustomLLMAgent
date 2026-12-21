import { reactive, watch } from 'vue'
import { Dark } from 'quasar'
import {
  api, ApiError, openSession, type DatabaseView, type InboxItem, type TelemetryView, type ThreadSummary,
} from './api'

type Theme = 'light' | 'dark'

export const store = reactive({
  ready: false,
  signedOut: false,
  threads: [] as ThreadSummary[],
  threadsError: '' as string,
  threadsLoading: true,
  theme: 'light' as Theme,
  inspectorOpen: true,
  inbox: [] as InboxItem[],
  // Browser notifications are off until the user turns them on with a click.
  notify: false,
  // The mix a run gets when none is chosen. null: the endpoint from .env.
  mix: null as string | null,
  // Which database holds checkpoints and memory.
  database: null as DatabaseView | null,
  // Where traces go (the local Phoenix), when telemetry is on.
  telemetry: null as TelemetryView | null,
})

// The tab title carries the number of items waiting on the user.
watch(
  () => store.inbox.length,
  (count, before) => {
    document.title = count ? `(${count}) Agent` : 'Agent'
    if (count > (before ?? 0) && store.notify && 'Notification' in window && Notification.permission === 'granted') {
      const newest = store.inbox[store.inbox.length - 1]
      new Notification('Agent: approval needed', { body: `${newest.call.tool} in "${newest.task ?? newest.thread_id}"` })
    }
  },
)

// Only ever called from a click.
export async function enableNotifications(): Promise<string> {
  if (!('Notification' in window)) return 'This browser has no notifications.'
  const answer = await Notification.requestPermission()
  store.notify = answer === 'granted'
  localStorage.setItem('notify', store.notify ? 'on' : 'off')
  return store.notify ? '' : 'The browser did not allow notifications.'
}

export function disableNotifications(): void {
  store.notify = false
  localStorage.setItem('notify', 'off')
}

function systemTheme(): Theme {
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

export function applyTheme(theme: Theme, persist = false): void {
  store.theme = theme
  Dark.set(theme === 'dark')
  document.documentElement.dataset.theme = theme
  if (persist) localStorage.setItem('theme', theme)
}

// Called after Quasar is installed.
export function initTheme(): void {
  const saved = localStorage.getItem('theme')
  applyTheme(saved === 'dark' || saved === 'light' ? saved : systemTheme())
}

export async function start(): Promise<void> {
  try {
    const session = await openSession()
    store.mix = session.mix
    store.database = session.database
    store.telemetry = session.telemetry
    store.signedOut = false
  } catch (error) {
    store.signedOut = error instanceof ApiError && error.status === 401
    if (!store.signedOut) store.threadsError = (error as Error).message
  }
  store.notify = localStorage.getItem('notify') === 'on' && 'Notification' in window &&
    Notification.permission === 'granted'
  store.ready = true
  if (!store.signedOut) {
    await refreshThreads()
    window.setInterval(refreshThreads, 3000)
  }
}

export async function refreshThreads(): Promise<void> {
  try {
    const [data, inbox] = await Promise.all([
      api<{ threads: ThreadSummary[] }>('/api/threads'),
      api<{ items: InboxItem[] }>('/api/inbox'),
    ])
    store.threads = data.threads
    store.inbox = inbox.items
    store.threadsError = ''
  } catch (error) {
    store.threadsError = (error as Error).message
  } finally {
    store.threadsLoading = false
  }
}
