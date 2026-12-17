@echo off
rem One request without the microphone: sankalpa-run.cmd guide "What time is it?"   (modes: guide, drive, dry-run)
cd /d "%~dp0.."
".venv\Scripts\python.exe" -u src\run_freefall.py --mode %1 --text %2
