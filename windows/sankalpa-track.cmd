@echo off
rem The tracker by hand: sankalpa-track.cmd pen ^| --stop ^| --status ^| --quit
cd /d "%~dp0.."
".venv\Scripts\python.exe" src\tracker.py %*
