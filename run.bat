@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHON=D:\Python313\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -m app.main
if errorlevel 1 pause
