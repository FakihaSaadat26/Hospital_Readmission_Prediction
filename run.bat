@echo off
REM CardioSentinel - Complete Workflow Script (Windows)

setlocal enabledelayedexpansion

echo ================================
echo 🏥 CardioSentinel Setup ^& Run
echo ================================
echo.

REM Step 1: Check Python
echo ✓ Checking Python...
python --version

REM Step 2: Install dependencies
echo.
echo 📦 Installing dependencies...
pip install -r requirements.txt -q

REM Step 3: Run setup
echo.
echo ⚙️  Running setup...
python setup.py

REM Step 4: Train model (optional)
echo.
set /p trainModel="Train model now? (y/n) "
if /i "!trainModel!"=="y" (
    echo.
    echo 🤖 Training model...
    python train.py
)

REM Step 5: Run server
echo.
set /p runServer="Start web server? (y/n) "
if /i "!runServer!"=="y" (
    echo.
    echo 🌐 Starting Flask server...
    echo 📍 Open browser: http://localhost:5000
    python app.py
)

echo.
echo ✅ Complete!
pause
