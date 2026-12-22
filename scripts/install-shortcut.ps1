# Create the "Custom LLM Agent" shortcut on the Desktop and in the Start Menu.
#
#   powershell -ExecutionPolicy Bypass -File scripts/install-shortcut.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/install-shortcut.ps1 -Remove
#
# Double-clicking the shortcut runs scripts/start.ps1. To have it on the
# taskbar, right-click the shortcut and choose "Pin to taskbar" (Windows does
# not let a script pin for you). Run this again after moving the project folder.
param(
    [switch]$Remove
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$name = 'Custom LLM Agent.lnk'
$places = @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))

foreach ($place in $places) {
    $path = Join-Path $place $name
    if ($Remove) {
        if (Test-Path $path) {
            Remove-Item $path
            Write-Host "Removed $path"
        }
        continue
    }
    $shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
    $shortcut.TargetPath = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $shortcut.Arguments = '-NoProfile -ExecutionPolicy Bypass -File "' + (Join-Path $root 'scripts\start.ps1') + '"'
    $shortcut.WorkingDirectory = $root
    $shortcut.IconLocation = (Join-Path $root 'assets\agent.ico') + ',0'
    $shortcut.Description = 'Start Docker, the model server and the agent UI, and open it in the browser'
    $shortcut.Save()
    Write-Host "Created $path"
}
