# Start everything the agent needs and open its UI in the browser.
#
#   powershell -File scripts/start.ps1
#
# Double-click "Start Agent.cmd" in the project folder, or the "Custom LLM
# Agent" shortcut that scripts/install-shortcut.ps1 creates, to run this.
#
# In order: Docker Desktop (shell commands only run in its sandbox
# container), the local model server if it is Ollama and is not answering,
# then the UI server. The one-time sign-in link the server prints is opened in
# the default browser. Closing this window, or Ctrl+C, stops the UI server;
# Docker and Ollama are left running.
param(
    [int]$Port = 8787,
    [ValidateSet('safe', 'sandboxed')][string]$Safety = 'sandboxed',
    # Start everything but leave the browser alone.
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$Host.UI.RawUI.WindowTitle = 'Custom LLM Agent'

function Say([string]$Text) { Write-Host "[start] $Text" }

function Test-Port([int]$Number) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $client.Connect('127.0.0.1', $Number)
        return $true
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Test-Docker {
    $ErrorActionPreference = 'Continue'
    & docker info --format '{{.ServerVersion}}' *> $null
    return ($LASTEXITCODE -eq 0)
}

# The UI is already up: a second server could not take the port. Open what is there.
if (Test-Port $Port) {
    Say "The agent is already running on port $Port."
    if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$Port/" }
    Say 'If the browser says "Not signed in", close the other agent window and start again for a new sign-in link.'
    Start-Sleep -Seconds 6
    exit 0
}

# 1. Docker.
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Say 'Docker is not installed. The UI will start, but a run cannot: install Docker Desktop.'
} elseif (Test-Docker) {
    Say 'Docker is running.'
} else {
    Say 'Starting Docker Desktop...'
    $ErrorActionPreference = 'Continue'
    & docker desktop start --detach *> $null
    $ErrorActionPreference = 'Stop'
    $deadline = (Get-Date).AddSeconds(120)
    while (-not (Test-Docker) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 3 }
    if (Test-Docker) {
        Say 'Docker is running.'
    } else {
        Say 'Docker did not come up in two minutes. The UI will start; its Health page has a Start Docker button.'
    }
}

# 2. The model server, when .env points at a local Ollama and it is not answering.
$baseUrl = ''
if (Test-Path '.env') {
    $line = Get-Content '.env' | Where-Object { $_ -match '^\s*BASE_URL\s*=' } | Select-Object -First 1
    if ($line) { $baseUrl = ($line -split '=', 2)[1].Trim().Trim('"').Trim("'") }
}
if ($baseUrl -match '^http://(localhost|127\.0\.0\.1):11434(/|$)') {
    if (Test-Port 11434) {
        Say 'Ollama is running.'
    } elseif (Get-Command ollama -ErrorAction SilentlyContinue) {
        Say 'Starting Ollama...'
        Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden
        $deadline = (Get-Date).AddSeconds(30)
        while (-not (Test-Port 11434) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 1 }
        if (Test-Port 11434) { Say 'Ollama is running.' } else { Say 'Ollama did not answer. The Health page will say so.' }
    } else {
        Say 'The model endpoint in .env is Ollama, which is not installed or not on PATH.'
    }
}

# 3. The UI server. Its output is shown here as it comes; the sign-in link is opened once.
if (Get-Command uv -ErrorAction SilentlyContinue) {
    $exe = 'uv'; $prefix = @('run')
} else {
    $exe = 'python'; $prefix = @('-m', 'uv', 'run')
}
$arguments = $prefix + @('agent', '--ui', '--safety', $Safety, '--port', "$Port")
$env:PYTHONUNBUFFERED = '1'
Say "Starting the agent UI on port $Port (safety: $Safety). Keep this window open; close it to stop the agent."
$opened = $false
$ErrorActionPreference = 'Continue'
& $exe @arguments 2>&1 | ForEach-Object {
    $text = "$_"
    Write-Host $text
    if (-not $opened -and $text -match '(http://127\.0\.0\.1:\d+/auth\?token=\S+)') {
        $opened = $true
        if (-not $NoBrowser) { Start-Process $Matches[1] }
    }
}
$code = $LASTEXITCODE
if ($code -ne 0) {
    Say "The agent stopped with an error (exit code $code). Read the lines above."
    Read-Host 'Press Enter to close'
}
exit $code
