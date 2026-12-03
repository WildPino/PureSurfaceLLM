@echo off
rem OpenCode on the local psl server. See README.md in this folder.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0psl-code.ps1" %*
