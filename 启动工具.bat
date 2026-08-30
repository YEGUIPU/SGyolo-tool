@echo off
setlocal
cd /d "%~dp0"
title YOLO Tool
set "PY=%~dp0envs310\python.exe"
if not exist "%PY%" (
    echo [ERROR] runtime not found: %PY%
    echo Please keep the envs310 folder alongside this tool.
    pause
    exit /b 1
)
echo Starting YOLO Tool ...
"%PY%" "%~dp0src\run.py"
if errorlevel 1 pause
endlocal