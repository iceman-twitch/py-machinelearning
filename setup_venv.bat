@echo off
REM Create the virtual environment and install dependencies.
setlocal

if not exist "venv\" (
    echo Creating virtual environment in .\venv ...
    python -m venv venv
) else (
    echo Virtual environment already exists.
)

echo Activating virtual environment...
call venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing dependencies...
pip install -r requirements.txt

echo Deactivating...
call venv\Scripts\deactivate.bat

echo.
echo Setup complete. Next: run_train.bat
endlocal
