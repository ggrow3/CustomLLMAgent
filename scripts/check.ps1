# The phase check (spec/core.md C7).
#
#   powershell -File scripts/check.ps1 -Phase N
#
# Runs each step in order and stops at the first failure.
param(
    [Parameter(Mandatory = $true)][int]$Phase
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# Use `uv` when it is on PATH, otherwise the copy installed as a Python module.
if (Get-Command uv -ErrorAction SilentlyContinue) {
    function Invoke-Uv { & uv @args }
} else {
    function Invoke-Uv { & python -m uv @args }
}

function Step([string]$Name, [scriptblock]$Body) {
    Write-Host "== $Name"
    & $Body
    if ($LASTEXITCODE -ne 0) {
        Write-Host "CHECK FAILED at: $Name"
        exit 1
    }
}

# 1. Build the UI when there is one.
if (Test-Path (Join-Path $root 'ui')) {
    Step 'ui: npm ci' { npm --prefix ui ci }
    Step 'ui: npm run build' { npm --prefix ui run build }
}

# 2. Every Done ID in phases 1..N has a test.
Step "trace: Done IDs for phases 1..$Phase" { Invoke-Uv run python scripts/trace.py $Phase }

# 3. From Phase 2 on, Docker must be running.
if ($Phase -ge 2) {
    Step 'docker is running' {
        docker info *> $null
        if ($LASTEXITCODE -ne 0) {
            Write-Host 'Docker is not running. Start Docker Desktop and run the check again.'
        }
    }
}

# 4. The full test suite.
Step 'pytest' { Invoke-Uv run pytest tests -q }

Write-Host "CHECK PASSED for phase $Phase"
exit 0
