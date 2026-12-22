@echo off
rem Paperazzi one-click start: launches llama-server (if not running) and the translation web UI at http://127.0.0.1:7860
cd /d "%~dp0"
curl -s --max-time 2 http://127.0.0.1:8080/health | find "ok" >nul
if not errorlevel 1 goto ready
echo Starting translation server...
start "llama-server" /min cmd /c "%~dp0start_server.bat"
:wait
timeout /t 2 /nobreak >nul
curl -s --max-time 2 http://127.0.0.1:8080/health | find "ok" >nul
if errorlevel 1 goto wait
:ready
echo Translation server ready.
rem close a web UI left over from an earlier start so the latest version is always the one served
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*-m app.webui*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
echo Opening web UI...
uv run python -m app.webui
