@echo off
echo ========================================
echo National Flag Identification - Setup
echo ========================================
echo.

cd /d "%~dp0"

echo [Step 1] Checking for Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.10 or 3.11 from https://www.python.org/downloads/
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version') do set PYVER=%%i
echo Found Python %PYVER%

echo.
echo [Step 2] Creating virtual environment...
python -m venv .venv

echo.
echo [Step 3] Activating virtual environment...
call .venv\Scripts\activate.bat

echo.
echo [Step 4] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [Step 5] Installing dependencies...
python -m pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo ERROR: Failed to install dependencies.
    echo The issue might be with TensorFlow compatibility.
    echo Trying alternative approach...
    python -m pip install numpy pandas pillow matplotlib seaborn scikit-learn
    python -m pip install tensorflow-cpu tensorflow keras
    if errorlevel 1 (
        echo ERROR: Could not install TensorFlow. Please check Python version.
        pause
        exit /b 1
    )
)

echo.
echo ========================================
echo Setup complete!
echo ========================================
echo.
echo To train the model (two-stage pipeline), run:
echo   python run_pipeline.py
echo.
echo To evaluate, run:
echo   python evaluate.py
echo.
echo To predict, run:
echo   python predict.py --image "path\to\image.png"
echo.

pause