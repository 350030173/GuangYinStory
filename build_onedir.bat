@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHON=D:\Python313\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -m pip install -r requirements-dev.txt
if errorlevel 1 (
    echo 依赖安装失败。
    pause
    exit /b 1
)
"%PYTHON%" -m PyInstaller --noconfirm --clean guangyin.spec
if errorlevel 1 (
    echo 打包失败。
    pause
    exit /b 1
)
echo.
echo 打包完成：dist\GuangYinStory\GuangYinStory.exe
echo 分发时需要复制整个 dist\GuangYinStory 文件夹。
pause
