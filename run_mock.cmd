@echo off
REM REAL code path with a MOCK ESP32 (localhost WebSocket + simulated USB telemetry). No hardware, results SIM_ONLY.
cd /d %~dp0
call .venv\Scripts\activate.bat
python run_app.py --mock %*
