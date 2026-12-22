# Stop the agent that scripts/start.ps1 started.
#
#   powershell -File scripts/stop.ps1
#
# Double-click "Stop Agent.cmd" in the project folder, or the "Stop Custom LLM
# Agent" shortcut, to run this. It stops the launcher recorded in
# data\agent-<port>.pid and the UI server under it, or, with no such record,
# the agent's UI server listening on the port. Nothing else is stopped: Docker
# and Ollama are left running. Runs that were waiting are saved and are in the
# thread list the next time the agent starts.
param(
    [int]$Port = 8787,
    # Say the result in a message box instead of the console.
    [switch]$Hidden
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $root "data\agent-$Port.pid"

function Tell([string]$Text) {
    if ($Hidden) {
        $null = (New-Object -ComObject WScript.Shell).Popup($Text, 5, 'Custom LLM Agent', 64)
    } else {
        Write-Host "[stop] $Text"
    }
}

function Get-CommandLine([int]$Id) {
    $found = Get-CimInstance Win32_Process -Filter "ProcessId = $Id" -ErrorAction SilentlyContinue
    if ($found) { return "$($found.CommandLine)" }
    return ''
}

$target = $null
# 1. The launcher, when it left its process id and is still that launcher.
if (Test-Path $pidFile) {
    $id = 0
    if ([int]::TryParse((Get-Content $pidFile -TotalCount 1).Trim(), [ref]$id) -and
        (Get-CommandLine $id) -match 'start\.ps1') {
        $target = $id
    }
}
# 2. Otherwise the server on the port, only if it is the agent's UI server.
if (-not $target) {
    $listening = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($listening -and (Get-CommandLine $listening.OwningProcess) -match 'agent.*--ui') {
        $target = $listening.OwningProcess
    } elseif ($listening) {
        Tell "Port $Port is in use by a program that is not the agent. Nothing was stopped."
        exit 1
    }
}

if (-not $target) {
    Remove-Item $pidFile -ErrorAction SilentlyContinue
    Tell "The agent is not running on port $Port."
    exit 0
}

# The process and everything it started (uv, python).
$ErrorActionPreference = 'Continue'
& taskkill /PID $target /T /F *> $null
Remove-Item $pidFile -ErrorAction SilentlyContinue
Tell "The agent on port $Port is stopped. Waiting runs are saved."
exit 0
