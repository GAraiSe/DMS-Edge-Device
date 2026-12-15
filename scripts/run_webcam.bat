@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "PY=HTN\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo === DMS Edge AI - Windows Webcam Demo (Env: %PY%) ===
echo Phim nong: [c] Calibrate goc dau, [d] Bat/tat Distraction, [r] Reset PERCLOS, [q/ESC] Thoat
"%PY%" main.py --source 0 --audio --enable-pose-alert %*
if errorlevel 1 (
    echo.
    echo [ERROR] Chuong trinh ket thuc voi ma loi %ERRORLEVEL%.
)
pause
