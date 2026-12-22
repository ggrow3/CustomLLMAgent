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
#
# With -Hidden (how the shortcut and "Start Agent.cmd" run it, through
# scripts/hidden.vbs) there is no window: what would be printed goes to
# data\agent.log, a problem is shown in a message box, and scripts/stop.ps1
# ("Stop Agent.cmd", or the "Stop Custom LLM Agent" shortcut) stops the agent.
param(
    [int]$Port = 8787,
    [ValidateSet('safe', 'sandboxed')][string]$Safety = 'sandboxed',
    # Start everything but leave the browser alone.
    [switch]$NoBrowser,
    # No window: log to data\agent.log and report problems in a message box.
    [switch]$Hidden
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not $Hidden) { $Host.UI.RawUI.WindowTitle = 'Custom LLM Agent' }
$dataDir = Join-Path $root 'data'
$log = Join-Path $dataDir 'agent.log'
$pidFile = Join-Path $dataDir "agent-$Port.pid"

# One line of output: to the window, or to the log when there is none.
function Out-Line([string]$Text) {
    if ($Hidden) {
        Add-Content -Path $log -Value $Text -Encoding utf8
    } else {
        Write-Host $Text
    }
}

function Say([string]$Text) { Out-Line "[start] $Text" }

# Something the user has to know. With no window, a message box.
function Tell([string]$Text) {
    Say $Text
    if ($Hidden) {
        $null = (New-Object -ComObject WScript.Shell).Popup($Text, 0, 'Custom LLM Agent', 48)
    }
}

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
    if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$Port/" }
    if (-not $Hidden) {
        Say "The agent is already running on port $Port."
        Say 'If the browser says "Not signed in", stop the agent (Stop Agent.cmd) and start it again for a new sign-in link.'
        Start-Sleep -Seconds 6
    }
    exit 0
}

if ($Hidden) {
    New-Item -ItemType Directory -Force -Path $dataDir | Out-Null
    Set-Content -Path $log -Value "[start] $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') starting on port $Port" -Encoding utf8
}

# 1. Docker.
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Tell 'Docker is not installed. The UI will start, but a run cannot: install Docker Desktop.'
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
if ($Hidden) {
    Say "Starting the agent UI on port $Port (safety: $Safety). Stop it with Stop Agent.cmd."
    # What scripts/stop.ps1 stops: this process and the server under it.
    Set-Content -Path $pidFile -Value $PID -Encoding ascii
} else {
    Say "Starting the agent UI on port $Port (safety: $Safety). Keep this window open; close it to stop the agent."
}
$opened = $false
$ErrorActionPreference = 'Continue'
& $exe @arguments 2>&1 | ForEach-Object {
    $text = "$_"
    if (-not $opened -and $text -match '(http://127\.0\.0\.1:\d+/auth\?token=\S+)') {
        $opened = $true
        if (-not $NoBrowser) { Start-Process $Matches[1] }
        # The link works once and has just been used: it is not kept in a file.
        if ($Hidden -and -not $NoBrowser) { $text = $text -replace 'token=\S+', 'token=(opened in the browser)' }
    }
    Out-Line $text
}
$code = $LASTEXITCODE
if ($Hidden) { Remove-Item $pidFile -ErrorAction SilentlyContinue }
if ($code -ne 0) {
    if ($Hidden) {
        Tell "The agent stopped with an error (exit code $code). The details are in $log"
    } else {
        Say "The agent stopped with an error (exit code $code). Read the lines above."
        Read-Host 'Press Enter to close'
    }
}
exit $code
