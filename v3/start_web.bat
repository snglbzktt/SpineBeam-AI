@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m streamlit run web_app.py
pause
