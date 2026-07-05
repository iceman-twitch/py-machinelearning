@echo off
REM Run the unit / integration test suite.
setlocal

if not exist "venv\" (
    echo Virtual environment not found. Run setup_venv.bat first.
    exit /b 1
)

call venv\Scripts\activate.bat
pytest -v
call venv\Scripts\deactivate.bat

endlocal
