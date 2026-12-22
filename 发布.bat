@echo off
chcp 936 >nul
cd /d "%~dp0"

echo ============================================
echo   发布发行版：exe -> GitHub Release + Gitee Release
echo   （exe 不进 Git 仓库，走发行版附件）
echo ============================================
echo.

if not exist "dist_single\GuangYinStory.exe" (
    echo [错误] 没有找到 dist_single\GuangYinStory.exe
    echo        请先双击 build.bat 打包。
    pause
    exit /b 1
)

set "PYEXE="
if exist "D:\Python313\python.exe" set "PYEXE=D:\Python313\python.exe"
if not defined PYEXE (
    for /f "delims=" %%p in ('where python 2^>nul') do if not defined PYEXE set "PYEXE=%%p"
)
if not defined PYEXE (
    echo [错误] 没有找到 python。
    pause
    exit /b 1
)

if not exist "release_token.txt" (
    echo [错误] 缺少 release_token.txt
    echo        Gitee 令牌: https://gitee.com/profile/personal_access_tokens  勾选 projects
    echo        GitHub令牌: https://github.com/settings/tokens               勾选 repo
    echo        文件格式（每行 KEY=VALUE）:
    echo            GITEE_TOKEN=你的gitee令牌
    echo            GITHUB_TOKEN=你的github令牌
    pause
    exit /b 1
)

set "VER=%~1"
if not "%VER%"=="" set "VER=v%VER:"=%"
if "%VER%"=="" (
    set /p "VER=请输入版本号（例如 1.0.0）: "
    if not "%VER%"=="" set "VER=v%VER:"=%"
)
if "%VER%"=="" (
    echo [错误] 版本号不能为空。
    pause
    exit /b 1
)

"%PYEXE%" "tools\publish_release.py" --version %VER%
set "RC=%ERRORLEVEL%"

echo.
if not "%RC%"=="0" echo [提示] 发布过程中有失败项，请看上面的提示。
pause
exit /b %RC%
