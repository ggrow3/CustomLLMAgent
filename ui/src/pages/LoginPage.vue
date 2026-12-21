<script setup lang="ts">
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import { ApiError, signIn } from '../api'
import { signedIn, store } from '../store'

// The sign-in page of a remote server (`deployment-and-api.md` R1). A local
// server has no such page: it is opened with its start link.
const router = useRouter()
const user = ref('')
const password = ref('')
const busy = ref(false)
// The identity provider sends the browser back here when it would not sign the person in.
const refused = new URLSearchParams(window.location.search).has('refused')
const error = ref(refused ? 'The identity provider did not sign you in, or your account is not a user of this server.' : '')

async function submit(): Promise<void> {
  if (busy.value) return
  busy.value = true
  error.value = ''
  try {
    await signIn(user.value.trim(), password.value)
    password.value = ''
    if (await signedIn()) void router.replace('/')
  } catch (cause) {
    const status = cause instanceof ApiError ? cause.status : 0
    error.value = status === 401 ? 'That user name and password do not match.' : (cause as Error).message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div class="page" data-testid="login-page">
    <form v-if="store.authMode === 'password'" class="login" data-testid="login-form" @submit.prevent="submit">
      <h1>Sign in</h1>
      <p class="muted">This agent server is reached over the network. Sign in to see your threads.</p>
      <label for="login-user">User name</label>
      <input id="login-user" v-model="user" name="username" autocomplete="username" autocapitalize="none"
        spellcheck="false" required data-testid="login-user" />
      <label for="login-password">Password</label>
      <input id="login-password" v-model="password" name="password" type="password" autocomplete="current-password"
        required data-testid="login-password" />
      <p v-if="error" class="state error" role="alert" data-testid="login-error">{{ error }}</p>
      <q-btn type="submit" color="primary" no-caps unelevated class="q-mt-md" label="Sign in" :loading="busy"
        data-testid="login-submit" />
    </form>
    <div v-else class="login" data-testid="login-oidc">
      <h1>Sign in</h1>
      <p class="muted">
        This agent server is reached over the network. It signs its users in through your organisation's identity
        provider.
      </p>
      <p v-if="error" class="state error" role="alert" data-testid="login-error">{{ error }}</p>
      <q-btn href="/auth/oidc/start" color="primary" no-caps unelevated label="Sign in with single sign-on"
        data-testid="login-oidc-start" />
    </div>
  </div>
</template>
