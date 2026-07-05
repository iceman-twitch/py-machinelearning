@echo off
REM Train the models and save the best one to .\models
setlocal

if not exist "venv\" (
    echo Virtual environment not found. Run setup_venv.bat first.
    exit /b 1
)

call venv\Scripts\activate.bat
python -m src.train
call venv\Scripts\deactivate.bat

endlocal
