@echo off
setlocal DisableDelayedExpansion
title Konten Dojo Repair and Update
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
setlocal EnableDelayedExpansion

set "REPO_DIRECT=https://github.com/iqichen/konten-dojo.git"
set "REPO_MIRROR=https://gh-proxy.com/https://github.com/iqichen/konten-dojo.git"

echo ==================================================
echo   魂天道场 · 老版本修复与一键更新工具
echo   会补齐代码与 Satori 3.0 权重，保留你的牌谱与环境
echo ==================================================
echo.

echo [1/4] 检查运行环境
where git >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Git，请先按 docs\GUIDE.md 安装 Git 后重试。
    goto failed
)

if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到 .venv 运行环境，请确认本文件已放入 konten-dojo 根目录，
    echo        或按 docs\GUIDE.md 重新完成安装。
    goto failed
)

if not exist ".git" (
    echo       检测到未绑定 Git 仓库，正在初始化并连接国内镜像...
    git init
    if errorlevel 1 goto failed
    git remote add origin "%REPO_MIRROR%"
    if errorlevel 1 goto failed
) else (
    echo       检测到现有 Git 仓库，正在检查更新源...
    set "ORIGIN_URL="
    for /f "delims=" %%i in ('git remote get-url origin 2^>nul') do set "ORIGIN_URL=%%i"
    if "!ORIGIN_URL!"=="" (
        echo       未配置 origin，正在添加国内镜像...
        git remote add origin "%REPO_MIRROR%"
        if errorlevel 1 goto failed
    ) else (
        echo !ORIGIN_URL! | findstr /i "ghfast.top" >nul
        if not errorlevel 1 (
            echo       检测到已失效镜像 ghfast.top，正在切换为 gh-proxy.com...
            git remote set-url origin "%REPO_MIRROR%"
            if errorlevel 1 goto failed
        )
    )
)

echo.
echo [2/4] 同步最新代码
git fetch origin main
if errorlevel 1 (
    echo       默认源拉取失败，正在尝试国内镜像...
    git fetch "%REPO_MIRROR%" main:refs/remotes/origin/main
    if errorlevel 1 (
        echo       国内镜像拉取失败，正在尝试 GitHub 原站...
        git fetch "%REPO_DIRECT%" main:refs/remotes/origin/main
        if errorlevel 1 (
            echo [错误] 无法连接到 GitHub 或国内镜像，请检查网络或开启代理后重试。
            goto failed
        )
    ) else (
        git remote set-url origin "%REPO_MIRROR%" >nul 2>&1
    )
)

echo.
rem Back up tracked edits only. Leave untracked and ignored user files in place.
rem Parse before stash or checkout can replace this running script.
(
set "BOOTSTRAP="
git rev-parse --verify HEAD >nul 2>&1
if errorlevel 1 (
    rem An extracted release has no HEAD. Only adopt matching program files.
    rem Never replace a nonempty index or a conflicting local file.
    git diff --cached --ita-visible-in-index --quiet --
    if errorlevel 1 (
        echo [错误] 仓库尚无提交且暂存区不为空或不可读。请先备份并检查 git status。
        goto failed
    )
    git read-tree origin/main
    if errorlevel 1 goto failed
    git diff --exit-code --name-only --diff-filter=d --
    if errorlevel 1 (
        git read-tree --empty
        echo [错误] 本地文件与目标版本不同或无法读取。请将列出的文件移至仓库外备份后重试。
        goto failed
    )
    rem The only changes left are missing files. Let checkout restore them.
    git add -u -- .
    if errorlevel 1 (
        git read-tree --empty
        goto failed
    )
    set "BOOTSTRAP=1"
) else (
    git stash push -m "auto-backup-before-repair"
    if errorlevel 1 (
        echo [错误] 备份失败，已停止修复，请先手动备份并检查 git status。
        goto failed
    )
    git diff --quiet HEAD --
    if errorlevel 1 (
        echo [错误] 仍有未备份的修改，已停止修复。
        goto failed
    )
)

echo       正在同步程序文件。如有本地修改，可用 git stash list 查看备份。
git checkout --no-overwrite-ignore -B main origin/main
if errorlevel 1 (
    if defined BOOTSTRAP (
        git rev-parse --verify HEAD >nul 2>&1
        if errorlevel 1 git read-tree --empty
    )
    echo [错误] 同步失败。若 Git 提示本地文件冲突，请先将列出的文件移至仓库外备份后重试。
    goto failed
)

if not exist "backend\__main__.py" (
    echo [错误] 核心文件仍不完整，请检查磁盘权限或杀毒软件拦截记录。
    goto failed
)

echo.
echo [3/4] 同步 Python 依赖
".venv\Scripts\python.exe" auto_update.py --sync-deps
if errorlevel 1 (
    echo [错误] Python 依赖同步失败，请检查网络和 .venv 环境后重新运行修复脚本。
    goto failed
)

echo.
echo [4/4] 校验 Satori 3.0 模型
".venv\Scripts\python.exe" auto_update.py --weights-only --repaired
if errorlevel 1 (
    echo.
    echo [提示] 代码已修复完成，但 Satori 3.0 模型包尚未通过校验。
    echo        请检查网络后再次双击 启动魂天道场.bat，脚本会自动补齐权重。
    goto failed
)

echo.
echo ==================================================
echo   修复与更新完成！以后双击 启动魂天道场.bat 即可。
echo ==================================================
echo.
pause
popd
exit /b 0
)

:failed
echo [提示] 请检查 Git 配置、磁盘可用空间及目录写入权限后重试。
echo.
pause
popd
exit /b 1
