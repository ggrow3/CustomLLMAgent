@echo off
rem Double-click to start Docker, the model server and the agent UI, and open the UI in the browser.
rem No window stays open: the output is in data\agent.log, and "Stop Agent.cmd" stops the agent.
rem The work is in scripts\start.ps1, started without a window by scripts\hidden.vbs.
start "" wscript.exe "%~dp0scripts\hidden.vbs" start.ps1 -Hidden %*
