@echo off
cd /d "%~dp0\frontend"
if not exist "node_modules" (
  echo Installing npm dependencies...
  call npm install
)
call npm run dev
