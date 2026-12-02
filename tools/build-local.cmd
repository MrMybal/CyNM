@echo off
chcp 65001 >nul
set VSLANG=1033
set "CYNM_VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%CYNM_VSWHERE%" (
  echo Visual Studio Installer with the C++ toolchain is required.
  exit /b 1
)
for /f "usebackq tokens=*" %%i in (`"%CYNM_VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "CYNM_VS_DIR=%%i"
if not defined CYNM_VS_DIR exit /b 1
call "%CYNM_VS_DIR%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
if errorlevel 1 exit /b %errorlevel%
set "PATH=%CYNM_VS_DIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%CYNM_VS_DIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cmake %*
