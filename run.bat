@echo off
cd /d "%~dp0"

echo ============================================
echo    Dian Dun Ming Jian - Fault Trust Engine
echo ============================================
echo.

python --version >nul 2>&1
if errorlevel 1 goto NOPY

python -c "import flask, catboost, sklearn, joblib, pandas, qrcode" >nul 2>&1
if errorlevel 1 goto INSTALL
goto RUN

:INSTALL
echo Missing dependencies, installing...
python -m pip install flask catboost scikit-learn joblib pandas qrcode
if errorlevel 1 goto FAIL

:RUN
echo Starting server, loading models (5-10 seconds)...
echo Browser will open automatically. Close this window to stop.
echo.
start "" cmd /c "timeout /t 12 >nul & start http://127.0.0.1:8000"
python app.py
goto END

:NOPY
echo [ERROR] Python not found. Please install Python 3.10+ first.
goto END

:FAIL
echo [ERROR] Dependency installation failed. Please check your network.
goto END

:END
echo.
pause
