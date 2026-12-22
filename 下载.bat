@echo off
chcp 936 >nul
cd /d "%~dp0"

echo ============================================
echo   下载：先拉取 Gitee，再拉取 GitHub
echo ============================================
echo.

where git >nul 2>nul
if errorlevel 1 (
    echo [错误] 没有找到 git，请先安装 Git 并加入 PATH。
    pause
    exit /b 1
)

set "PYEXE="
if exist "D:\Python313\python.exe" set "PYEXE=D:\Python313\python.exe"
if not defined PYEXE (
    for /f "delims=" %%p in ('where python 2^>nul') do if not defined PYEXE set "PYEXE=%%p"
)
if not defined PYEXE (
    echo [错误] 没有找到 python，请安装 Python 3 或修改 下载.bat 里的 PYEXE 路径。
    pause
    exit /b 1
)

"%PYEXE%" "tools\sync_pull.py" %*
set "RC=%ERRORLEVEL%"

echo.
if not "%RC%"=="0" echo [提示] 下载过程中有失败项，请看上面的提示。
pause
exit /b %RC%
