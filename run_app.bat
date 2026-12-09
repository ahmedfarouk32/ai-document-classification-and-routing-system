@echo off
rem SmartDoc demo: starts the app and opens it in the browser.
cd /d "%~dp0"
start "" http://127.0.0.1:8000
python app\main.py
