@echo off
rem Sankalpa on Windows: the wake-word listener. Close this window (or Ctrl+C) to stop.
cd /d "%~dp0.."
if not defined OPENROUTER_API_KEY if not defined GEMINI_API_KEY echo WARNING: Neither OPENROUTER_API_KEY nor GEMINI_API_KEY is set (setx OPENROUTER_API_KEY "sk-or-..." and open a new terminal)
if not exist "rs\target\release\sankalpa.exe" (
  echo Run windows\install.ps1 first.
  exit /b 1
)
"rs\target\release\sankalpa.exe" listen %*
