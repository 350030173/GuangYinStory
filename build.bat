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
echo Building single-file exe...
"%PYTHON%" -m PyInstaller --noconfirm --clean --distpath dist_single --workpath build_single guangyin_onefile.spec
if errorlevel 1 (
    echo Build failed.
    if not defined CI pause
    exit /b 1
)

echo.
echo Build complete: dist_single\GuangYinStory.exe
echo Copy this exe only. It creates GuangYinStory_data next to it on first run.
if not defined CI pause
