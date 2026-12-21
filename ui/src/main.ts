import { createApp } from 'vue'
import { createRouter, createWebHistory } from 'vue-router'
import { Dark, Notify, Quasar } from 'quasar'
import '@quasar/extras/material-icons/material-icons.css'
import 'quasar/dist/quasar.css'
import './style.css'
import App from './App.vue'
import HomePage from './pages/HomePage.vue'
import NewRunPage from './pages/NewRunPage.vue'
import HealthPage from './pages/HealthPage.vue'
import InboxPage from './pages/InboxPage.vue'
import MemoryPage from './pages/MemoryPage.vue'
import ModelsPage from './pages/ModelsPage.vue'
import CostsPage from './pages/CostsPage.vue'
import EvalsPage from './pages/EvalsPage.vue'
import ComparePage from './pages/ComparePage.vue'
import KeysPage from './pages/KeysPage.vue'
import SettingsPage from './pages/SettingsPage.vue'
import ThreadPage from './pages/ThreadPage.vue'
import { initTheme, start } from './store'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', component: HomePage },
    { path: '/new', component: NewRunPage },
    { path: '/health', component: HealthPage },
    { path: '/inbox', component: InboxPage },
    { path: '/memory', component: MemoryPage },
    { path: '/models', component: ModelsPage },
    { path: '/costs', component: CostsPage },
    { path: '/evals', component: EvalsPage },
    { path: '/compare', component: ComparePage },
    { path: '/settings', component: SettingsPage },
    { path: '/keys', component: KeysPage },
    // The sign-in page of a remote server. Signed in, there is nothing to do here.
    { path: '/login', component: HomePage },
    { path: '/threads/:id', component: ThreadPage, props: true },
    { path: '/:rest(.*)', redirect: '/' },
  ],
})

const app = createApp(App)
app.use(Quasar, { plugins: { Dark, Notify }, config: { notify: { position: 'bottom-right' } } })
initTheme()
app.use(router)
app.mount('#app')
void start()
