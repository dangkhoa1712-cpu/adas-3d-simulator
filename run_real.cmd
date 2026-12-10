@echo off
REM Usage: run_real.cmd [COM|auto] [laptop] [ws://ESP32:81/]
REM   default (no 2nd arg) = LAI BANG DIEN THOAI: app only reads USB, opens NO WebSocket, sends NO command.
REM   "laptop" = start in laptop-drive mode (press "Ket noi ESP32" to open ws://192.168.4.1:81/); you can also switch in the UI.
REM   examples:  run_real.cmd COM7            (phone drives)
REM              run_real.cmd COM7 laptop     (laptop drives, default ws://192.168.4.1:81/)
cd /d %~dp0
call .venv\Scripts\activate.bat
set ARGS=
if not "%1"=="" if /i not "%1"=="auto" set ARGS=--port %1
if /i "%2"=="laptop" set ARGS=%ARGS% --drive-mode laptop
if not "%3"=="" set ARGS=%ARGS% --ws %3
python run_app.py %ARGS%
