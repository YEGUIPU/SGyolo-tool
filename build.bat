@echo off
REM ============================================================
REM  YOLO 一体化工具 - 重新打包
REM  改完 src/ 下的代码后，双击本文件即可重新生成 exe
REM  产物在 dist\YOLO一体化工具\ 下，手动拷到分发目录覆盖即可
REM ============================================================
cd /d "%~dp0"

echo.
echo [1/2] cleaning old build ...
if exist build rmdir /s /q build
if exist dist  rmdir /s /q dist

echo [2/2] running PyInstaller ...
envs310\python.exe -m PyInstaller yolo-tool.spec --noconfirm

echo.
if exist "dist\SGyolo-一体化工具\SGyolo-一体化工具.exe" (
    echo BUILD OK -^> dist\SGyolo-一体化工具\
) else (
    echo BUILD FAILED - check output above
)
echo.
pause
