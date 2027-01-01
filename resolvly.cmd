@echo off
rem Resolvly launcher for Windows. Run: .\resolvly.cmd install
setlocal EnableExtensions
cd /d "%~dp0"
set "UV_VERSION=0.14.0"
set "UV_EXE="
for /f "delims=" %%I in ('where uv.exe 2^>nul') do if not defined UV_EXE set "UV_EXE=%%I"
if not defined UV_EXE if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if defined UV_EXE goto run

set "ANSWER="
for %%A in (%*) do if /i "%%~A"=="--yes" set "ANSWER=y"
echo Resolvly needs uv, a free tool that installs Python and its packages: https://docs.astral.sh/uv/
if not defined ANSWER set /p "ANSWER=Install uv %UV_VERSION% for your user account now? [y/N] "
if /i "%ANSWER%"=="y" goto install_uv
if /i "%ANSWER%"=="yes" goto install_uv
echo uv was not installed, so Resolvly cannot continue. 1>&2
exit /b 1

:install_uv
rem Started from PowerShell 7, this variable would make Windows PowerShell load incompatible modules.
set "PSModulePath="
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; irm https://astral.sh/uv/%UV_VERSION%/install.ps1 | iex"
if errorlevel 1 (
  echo Error: could not install uv. Check your internet connection and try again. 1>&2
  exit /b 1
)
set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if not exist "%UV_EXE%" (
  echo Error: uv was installed but not found. Open a new terminal and try again. 1>&2
  exit /b 1
)

:run
rem One line on purpose: `update` may replace this file while it is running.
rem Explicit codes: a bare `exit /b` reports success to `cmd /c` even after a failure.
set "UV=%UV_EXE%"
"%UV_EXE%" run --quiet --no-project --python 3.11 python scripts\local_app.py %* && exit /b 0 || exit /b 1
