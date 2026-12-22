@echo off
rem Double-click to start Docker, the model server and the agent UI, and open the UI in the browser.
rem The work is in scripts\start.ps1. "-ExecutionPolicy Bypass" applies to this one run of that one script.
title Custom LLM Agent
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start.ps1" %*
