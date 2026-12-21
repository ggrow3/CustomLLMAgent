import { reactive, watch } from 'vue'
import { Dark } from 'quasar'
import {
  api, ApiError, authInfo, onUnauthorized, openSession, signOut, type DatabaseView, type InboxItem,
  type TelemetryView, type ThreadSummary,
} from './api'

type Theme = 'light' | 'dark'

export const store = reactive({
  ready: false,
  signedOut: false,
  // Who is signed in. In local mode there is one user, `local`.
  user: '' as string,
  admin: false,
  // How the server is deployed, and how its users sign in (remote mode only).
  deploy: 'local' as 'local' | 'remote',
  authMode: null as 'password' | 'oidc' | null,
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

let polling: number | undefined

// Open the session. False: nobody is signed in.
async function enter(): Promise<boolean> {
  try {
    const session = await openSession()
    store.mix = session.mix
    store.database = session.database ?? null
    store.telemetry = session.telemetry ?? null
    store.user = session.user
    store.admin = session.admin
    store.deploy = session.deploy
    store.authMode = session.auth_mode
    store.signedOut = false
    store.threadsError = ''
  } catch (error) {
    store.signedOut = error instanceof ApiError && error.status === 401
    if (!store.signedOut) store.threadsError = (error as Error).message
    if (store.signedOut) {
      // Which sign-in to offer: the page for a remote server, the start link for a local one.
      try {
        const info = await authInfo()
        store.deploy = info.deploy
        store.authMode = info.auth_mode
      } catch {
        /* the signed-out page says what to do */
      }
    }
  }
  if (!store.signedOut && polling === undefined) {
    await refreshThreads()
    polling = window.setInterval(refreshThreads, 3000)
  }
  return !store.signedOut
}

function leave(): void {
  window.clearInterval(polling)
  polling = undefined
  store.signedOut = true
  store.user = ''
  store.admin = false
  store.threads = []
  store.inbox = []
}

export async function start(): Promise<void> {
  // A session that ended on the server (signed out, user removed) ends here too.
  onUnauthorized(() => {
    if (store.ready && !store.signedOut && store.deploy === 'remote') leave()
  })
  await enter()
  store.notify = localStorage.getItem('notify') === 'on' && 'Notification' in window &&
    Notification.permission === 'granted'
  store.ready = true
}

// After the sign-in page has signed someone in.
export function signedIn(): Promise<boolean> {
  return enter()
}

export async function leaveSession(): Promise<void> {
  try {
    await signOut()
  } finally {
    leave()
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
