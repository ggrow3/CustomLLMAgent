@echo off
rem Double-click to stop the agent that "Start Agent.cmd" or the desktop shortcut started.
rem The work is in scripts\stop.ps1. Docker and the model server are left running.
start "" wscript.exe "%~dp0scripts\hidden.vbs" stop.ps1 -Hidden %*
