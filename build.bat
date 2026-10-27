@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHON=D:\Python313\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"

echo 安装/检查依赖...
"%PYTHON%" -m pip install -r requirements-dev.txt
if errorlevel 1 (
    echo 依赖安装失败。
    pause
    exit /b 1
)

echo.
echo 开始打包单文件 exe...
"%PYTHON%" -m PyInstaller --noconfirm --clean --distpath dist_single --workpath build_single guangyin_onefile.spec
if errorlevel 1 (
    echo 打包失败。
    pause
    exit /b 1
)

echo.
echo 打包完成：dist_single\GuangYinStory.exe
if exist "dist_single\GuangYinStory.exe" (
    for %%F in ("dist_single\GuangYinStory.exe") do echo 文件大小：%%~zF 字节
)
echo 把这个 exe 单独复制给别人即可；首次运行会在旁边创建 GuangYinStory_data 文件夹。
pause
