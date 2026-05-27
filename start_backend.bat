@echo off
REM Start the cadrille backend on Windows.
cd /d "%~dp0\backend"

if exist "..\.venv\Scripts\activate.bat" call "..\.venv\Scripts\activate.bat"

if "%CADRILLE_CKPT%"=="" set CADRILLE_CKPT=maksimko123/cadrille-rl
if "%CADRILLE_PROCESSOR%"=="" set CADRILLE_PROCESSOR=Qwen/Qwen2-VL-2B-Instruct
if "%PORT%"=="" set PORT=8000

echo Checkpoint:   %CADRILLE_CKPT%
echo Processor:    %CADRILLE_PROCESSOR%
echo Listening on: http://0.0.0.0:%PORT%
echo.

uvicorn main:app --host 0.0.0.0 --port %PORT% --workers 1
