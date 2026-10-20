@echo off
title 3D Asset Maker
rem Starts the 3D asset maker inside WSL and opens it in the browser. Close this window to stop it.
rem The repository may sit inside WSL (\\wsl.localhost\DISTRO\...) or on a Windows drive.
rem usage: asset_maker.cmd [port]   (install first: setup/install.sh inside WSL - README)
setlocal
set "PORT=8765"
if not "%~1"=="" set "PORT=%~1"
set "HERE=%~dp0"
set "DISTRO="
if "%HERE:~0,2%"=="\\" for /f "tokens=2 delims=\" %%a in ("%HERE%") do set "DISTRO=-d %%a"
if not defined I3D_NO_BROWSER start "" cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:%PORT%"
wsl.exe %DISTRO% -e bash -lc "cd \"$(wslpath -u '%HERE%')\" && ./asset_maker.sh %PORT%"
pause
