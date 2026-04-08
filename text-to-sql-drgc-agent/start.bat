@echo off
cd /d "%~dp0"
call venv\Scripts\activate

echo Starting FastAPI backend...
start "FastAPI Backend" cmd /k "cd /d "%~dp0" && venv\Scripts\activate && python api.py"

timeout /t 3 /nobreak >nul

echo Starting Streamlit frontend...
start "Streamlit Frontend" cmd /k "cd /d "%~dp0" && venv\Scripts\activate && streamlit run app.py"

echo.
echo Both services are starting:
echo   Frontend: http://localhost:8501
echo   Backend:  http://localhost:8000
echo   API Docs: http://localhost:8000/docs
echo.
pause
