@echo off
rem Sankalpa's command line from any folder: windows\sankalpa.cmd run --mode guide --text "..."
"%~dp0..\rs\target\release\sankalpa.exe" %*
