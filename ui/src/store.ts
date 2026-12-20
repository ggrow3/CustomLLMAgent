import { reactive } from 'vue'
import { Dark } from 'quasar'
import { api, ApiError, openSession, type ThreadSummary } from './api'

type Theme = 'light' | 'dark'

export const store = reactive({
  ready: false,
  signedOut: false,
  threads: [] as ThreadSummary[],
  threadsError: '' as string,
  threadsLoading: true,
  theme: 'light' as Theme,
  inspectorOpen: true,
})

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
    await openSession()
    store.signedOut = false
  } catch (error) {
    store.signedOut = error instanceof ApiError && error.status === 401
    if (!store.signedOut) store.threadsError = (error as Error).message
  }
  store.ready = true
  if (!store.signedOut) {
    await refreshThreads()
    window.setInterval(refreshThreads, 3000)
  }
}

export async function refreshThreads(): Promise<void> {
  try {
    const data = await api<{ threads: ThreadSummary[] }>('/api/threads')
    store.threads = data.threads
    store.threadsError = ''
  } catch (error) {
    store.threadsError = (error as Error).message
  } finally {
    store.threadsLoading = false
  }
}
