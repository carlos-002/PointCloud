@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (py -3 -m venv .venv || python -m venv .venv)
if not exist .venv\Scripts\python.exe (
  echo Instala o Python em https://www.python.org/downloads/ e abre este ficheiro outra vez.
  pause
  exit /b 1
)
.venv\Scripts\python -c "import cv2, numpy" 2>nul || .venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
pause
