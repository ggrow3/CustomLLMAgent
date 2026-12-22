# Create the "Custom LLM Agent" and "Stop Custom LLM Agent" shortcuts on the
# Desktop and in the Start Menu.
#
#   powershell -ExecutionPolicy Bypass -File scripts/install-shortcut.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/install-shortcut.ps1 -Remove
#
# Double-clicking the first one does what "Start Agent.cmd" does: it runs
# scripts/start.ps1 with no window and opens the UI in the browser. The second
# does what "Stop Agent.cmd" does. To have one on the taskbar, right-click it
# and choose "Pin to taskbar" (Windows does not let a script pin for you). Run
# this again after moving the project folder.
param(
    [switch]$Remove
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $root 'scripts\hidden.vbs'
$shortcuts = @(
    @{ Name = 'Custom LLM Agent.lnk'; Script = 'start.ps1'; Icon = 'agent.ico'
       About = 'Start Docker, the model server and the agent UI, and open it in the browser' },
    @{ Name = 'Stop Custom LLM Agent.lnk'; Script = 'stop.ps1'; Icon = 'agent-stop.ico'
       About = 'Stop the agent UI server. Docker and the model server are left running' }
)
$places = @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))

foreach ($place in $places) {
    foreach ($item in $shortcuts) {
        $path = Join-Path $place $item.Name
        if ($Remove) {
            if (Test-Path $path) {
                Remove-Item $path
                Write-Host "Removed $path"
            }
            continue
        }
        $shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
        # Windows Script Host starts the script with no console window at all.
        $shortcut.TargetPath = Join-Path $env:SystemRoot 'System32\wscript.exe'
        $shortcut.Arguments = '"' + $runner + '" ' + $item.Script + ' -Hidden'
        $shortcut.WorkingDirectory = $root
        $shortcut.IconLocation = (Join-Path $root "assets\$($item.Icon)") + ',0'
        $shortcut.Description = $item.About
        $shortcut.Save()
        Write-Host "Created $path"
    }
}
