@echo off
REM Serve the trained model via FastAPI/uvicorn on http://127.0.0.1:8000
setlocal

if not exist "venv\" (
    echo Virtual environment not found. Run setup_venv.bat first.
    exit /b 1
)

if not exist "models\model.joblib" (
    echo No trained model found. Run run_train.bat first.
    exit /b 1
)

call venv\Scripts\activate.bat
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
call venv\Scripts\deactivate.bat

endlocal
