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

# Run Python in the project environment: through `uv` when it is on PATH,
# through uv installed as a Python module, or else with the project's own
# virtual environment directly.
$venvPython = Join-Path $root '.venv\Scripts\python.exe'
if (Get-Command uv -ErrorAction SilentlyContinue) {
    function Invoke-Python { & uv run python @args }
} else {
    $ErrorActionPreference = 'Continue'
    & python -m uv --version *> $null
    $hasUvModule = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = 'Stop'
    if ($hasUvModule) {
        function Invoke-Python { & python -m uv run python @args }
    } elseif (Test-Path $venvPython) {
        function Invoke-Python { & $venvPython @args }
    } else {
        Write-Host 'CHECK FAILED: uv was not found. Install it with: python -m pip install uv'
        exit 1
    }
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

# The UI tests drive a real browser; make sure it is installed (a no-op when it is).
if ($Phase -ge 3) {
    Step 'ui tests: browser installed' { Invoke-Python -m playwright install chromium }
}

# 2. Every Done ID in phases 1..N has a test.
Step "trace: Done IDs for phases 1..$Phase" { Invoke-Python scripts/trace.py $Phase }

# 3. From Phase 2 on, Docker must be running.
if ($Phase -ge 2) {
    Write-Host '== docker is running'
    $ErrorActionPreference = 'Continue'
    & docker info --format '{{.ServerVersion}}' *> $null
    $dockerUp = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = 'Stop'
    if (-not $dockerUp) {
        Write-Host 'Docker is not running. Start Docker Desktop and run the check again.'
        Write-Host 'Shell commands only ever run in the sandbox container, so the tests need it.'
        Write-Host 'CHECK FAILED at: docker is running'
        exit 1
    }
}

# From Phase 11 on, the Postgres tests need the database of docker-compose.yml.
if ($Phase -ge 11) {
    Write-Host '== postgres is running'
    $ErrorActionPreference = 'Continue'
    Invoke-Python scripts/pgcheck.py
    $pgUp = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = 'Stop'
    if (-not $pgUp) {
        Write-Host 'Postgres is not reachable. Start it: docker compose up -d postgres'
        Write-Host 'The tests use postgresql://agent:agent@127.0.0.1:5433/agent; set TEST_POSTGRES_URI to use another.'
        Write-Host 'CHECK FAILED at: postgres is running'
        exit 1
    }
}

# 4. The full test suite.
Step 'pytest' { Invoke-Python -m pytest tests -q }

Write-Host "CHECK PASSED for phase $Phase"
exit 0
