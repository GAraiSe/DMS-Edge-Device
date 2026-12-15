@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "PY=HTN\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo === DMS Edge AI - Web Dashboard (Env: %PY%) ===
echo Truy cap giao dien tai: http://127.0.0.1:8080
"%PY%" web_app.py --source 0 --host 127.0.0.1 --port 8080 %*
if errorlevel 1 (
    echo.
    echo [ERROR] Chuong trinh ket thuc voi ma loi %ERRORLEVEL%.
    pause
)
