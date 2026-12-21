@echo off
title grain-engine
cd /d "%~dp0"
".venv\Scripts\python.exe" -m grain_engine.app
if errorlevel 1 pause
