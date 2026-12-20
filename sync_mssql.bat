@echo off
setlocal
cd /d "%~dp0"
title Dong Bo Kho Bao Cao Microsoft SQL Server (FraudDetectionDW)
echo ================================================================
echo   KHOI TAO VA DONG BO KHO BAO CAO SQL SERVER (FraudDetectionDW)
echo ================================================================
echo.
python -m scripts.mssql_reporting_sync --verify --report-output data/experiments/mssql_reporting_verification.json
if errorlevel 1 (
    echo.
    echo [ERROR] Dong bo SQL Server that bai. Hay kiem tra dich vu SQL Server tren may.
    pause
    exit /b 1
)
echo.
echo [OK] Da khoi tao va dong bo thanh cong vao SQL Server (Database: FraudDetectionDW)!
echo Mo SSMS ket noi vao Server: localhost\SQLEXPRESS de truy van bang, View va Stored Procedure.
echo.
pause
exit /b 0
