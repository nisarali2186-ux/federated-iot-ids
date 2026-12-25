@echo off
cd /d "%~dp0"
python --version || (echo Please install Python 3.11 or newer from python.org and tick "Add to PATH". & pause & exit /b)
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt || (echo Package install failed. & pause & exit /b)
echo.
echo === Quick check: repeat two runs ===
python 1_quick_check.py
echo.
echo === Tables of the paper ===
python 2_make_tables.py
pause
