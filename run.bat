@echo off
cd /d "%~dp0"
title DocuMind AI - Local Ollama Assistant
echo ========================================================
echo         DocuMind AI: Local Document Intelligence
echo ========================================================
echo.

:: Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH!
    echo Please install Python 3.10 or 3.11 from python.org.
    pause
    exit /b 1
)

:: Check if Ollama is already listening on port 11434
netstat -ano | findstr /r ":11434 .*LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [OK] Ollama is already running in the background.
    goto :start_app
)

:: If not listening, check tasklist for ollama app
tasklist /fi "imagename eq ollama*" 2>nul | findstr /i "ollama" >nul 2>&1
if not errorlevel 1 (
    echo [OK] Ollama background service is active.
    goto :start_app
)

:: Otherwise, try to start ollama serve
echo [NOTE] Ollama is not running. Starting background instance...
start "" ollama serve
timeout /t 3 >nul

:start_app
echo.
echo Starting DocuMind AI web interface...
echo Opening in your browser at http://localhost:8501
echo.

python -m streamlit run app.py --server.port 8501
pause
