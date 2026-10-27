@echo off
cd /d "%~dp0"
set "PYTHON=D:\Python313\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"

echo Installing/checking dependencies...
"%PYTHON%" -m pip install -r requirements-dev.txt
if errorlevel 1 (
    echo Dependency installation failed.
    if not defined CI pause
    exit /b 1
)

echo.
echo Building folder version...
"%PYTHON%" -m PyInstaller --noconfirm --clean guangyin.spec
if errorlevel 1 (
    echo Build failed.
    if not defined CI pause
    exit /b 1
)

echo.
echo Build complete: dist\GuangYinStory\GuangYinStory.exe
echo Copy the whole dist\GuangYinStory folder.
if not defined CI pause
