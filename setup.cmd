@echo off
REM Create venv and install dependencies (Python 3.11/3.12, 64-bit)
cd /d %~dp0
py -3 -m venv .venv || goto :err
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :err
python -m unittest discover -s tests
echo.
echo Setup done. Run:  run_fake.cmd   (no hardware)   or   run_real.cmd
goto :eof
:err
echo SETUP FAILED
exit /b 1
