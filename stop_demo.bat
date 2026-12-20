@echo off
cd /d "%~dp0"
title Tat He Thong Fraud Detection
echo ========================================================
echo       DANG TAT CAC DICH VU CUA HE THONG...
echo ========================================================
echo.
docker compose -f docker-compose.demo.yml -f docker-compose.lakehouse.yml -f docker-compose.mssql.yml stop
if errorlevel 1 (
    echo [ERROR] Khong the dung Docker Compose.
    pause
    exit /b 1
)
echo.
echo [OK] Da tat toan bo container an toan va giai phong RAM!
echo.
echo Nhan phim bat ky de dong cua so nay...
pause >nul
