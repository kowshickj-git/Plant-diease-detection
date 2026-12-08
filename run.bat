@echo off
rem ===========================================================================
rem  Tea leaf classifier + spray rover - one-click launcher
rem
rem  Copy this whole folder to a Windows laptop and double-click run.bat.
rem  The first run builds a private Python environment inside the folder and
rem  installs what it needs; later runs skip straight to the menu.
rem
rem  You can also pass what you want straight in:
rem      run.bat web          leaf check page            http://127.0.0.1:8000
rem      run.bat rover        rover control, real ESP32  http://127.0.0.1:8001
rem      run.bat sim          rover control, no hardware
rem      run.bat detect       annotate a folder of photos
rem      run.bat setup        build or repair the environment, then stop
rem ===========================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "VENV=.venv"
set "PY=%VENV%\Scripts\python.exe"
set "STAMP=%VENV%\.installed"
rem Bump this when requirements-run.txt changes, to force a re-install.
set "WANT=run-deps-v1"

echo.
echo  ======================================================
echo    Tea leaf classifier  -  healthy / diseases / rover
echo  ======================================================
echo.

rem ---------------------------------------------------------------- 1. Python
if exist "%PY%" goto :have_venv

echo  [1/4] Looking for Python...
set "BASEPY="
for %%V in (3.12 3.11) do (
    if not defined BASEPY (
        py -%%V -c "import sys" >nul 2>&1 && set "BASEPY=py -%%V"
    )
)
if not defined BASEPY (
    python -c "import sys; raise SystemExit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)" >nul 2>&1 && set "BASEPY=python"
)
if not defined BASEPY (
    echo.
    echo  Could not find Python 3.11 or 3.12.
    echo.
    echo  This project pins torch 2.5.1, which has no build for 3.13 or newer,
    echo  so a very recent Python will not work either.
    echo.
    echo  Install 3.12 from  https://www.python.org/downloads/
    echo  and TICK "Add python.exe to PATH" in the installer.
    echo.
    pause
    exit /b 1
)
for /f "delims=" %%I in ('%BASEPY% -c "import sys;print(sys.version.split()[0])"') do set "PYVER=%%I"
echo        using Python !PYVER!

echo  [2/4] Creating the environment in %VENV% ...
%BASEPY% -m venv "%VENV%"
if errorlevel 1 (
    echo.
    echo  Could not create the virtual environment. See the message above.
    pause
    exit /b 1
)

:have_venv
rem ------------------------------------------------------------ 2. Packages
if not exist "%STAMP%" goto :probe_imports
set /p GOT=<"%STAMP%"
if "%GOT%"=="%WANT%" goto :have_deps

:probe_imports
rem An environment built before this script existed - or one carried over on a
rem USB stick - may already be complete. Importing is far quicker than asking
rem pip, and it avoids tearing down a working torch for no reason.
echo  [3/4] Checking packages...
"%PY%" -c "import torch, torchvision, timm, cv2, scipy, serial, PIL, numpy" >nul 2>&1
if not errorlevel 1 (
    echo        everything is already installed
    goto :mark_installed
)

echo        installing. The first time takes a while - torch is big.
echo.

rem Is there an NVIDIA GPU? The CUDA build is about 2.5 GB, the CPU one about
rem 200 MB, and the CPU one runs everything here, only slower: roughly one
rem camera frame a second instead of fifteen.
set "GPU=0"
nvidia-smi -L >nul 2>&1 && set "GPU=1"

"%PY%" -m pip install --upgrade pip --quiet

if "%GPU%"=="1" (
    echo        NVIDIA GPU found - installing the CUDA build of torch
    "%PY%" -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --extra-index-url https://download.pytorch.org/whl/cu121
) else (
    echo        No NVIDIA GPU - installing the smaller CPU-only torch
    "%PY%" -m pip install torch==2.5.1 torchvision==0.20.1
)
if errorlevel 1 goto :pipfail

"%PY%" -m pip install -r requirements-run.txt
if errorlevel 1 goto :pipfail
echo.
echo        packages installed.

:mark_installed
> "%STAMP%" echo %WANT%
goto :have_deps

:pipfail
echo.
echo  Installing the packages failed. The usual causes:
echo    - no internet connection
echo    - Windows Smart App Control blocking a brand-new DLL (WinError 4551).
echo      The versions here are pinned old on purpose to avoid that; if it
echo      still happens, turn Smart App Control off in Windows Security.
echo.
pause
exit /b 1

:have_deps

rem ----------------------------------------------------------- 3. The model
echo  [4/4] Checking the model...
if not exist "models\tea_leaf_classifier.pt" (
    echo.
    echo  models\tea_leaf_classifier.pt is missing.
    echo  Copy it from the other machine, or fetch it with:  git lfs pull
    echo.
    pause
    exit /b 1
)
for %%A in ("models\tea_leaf_classifier.pt") do set "MSIZE=%%~zA"
if !MSIZE! LSS 1000000 (
    echo.
    echo  models\tea_leaf_classifier.pt is only !MSIZE! bytes, so it is a Git LFS
    echo  pointer, not the real 106 MB model. This happens when the repository
    echo  was cloned without Git LFS installed. Fix it with:
    echo.
    echo      git lfs install
    echo      git lfs pull
    echo.
    echo  Or just copy the real file over from the machine that has it.
    echo.
    pause
    exit /b 1
)
echo        model present - !MSIZE! bytes
echo.

rem --------------------------------------------------------------- 4. Launch
set "WHAT=%~1"
if not "%WHAT%"=="" goto :dispatch

:menu
echo  ---------------------------------------------------------------
echo    1   Leaf check page        upload a photo + live camera
echo    2   Rover control          camera + ESP32 spraying
echo    3   Rover control          no hardware, simulated rover
echo    4   Detect a folder of photos
echo    5   Re-install the packages
echo    6   Quit
echo  ---------------------------------------------------------------
echo.
set "CHOICE="
set /p "CHOICE=  Pick a number: "
if "%CHOICE%"=="1" set "WHAT=web"
if "%CHOICE%"=="2" set "WHAT=rover"
if "%CHOICE%"=="3" set "WHAT=sim"
if "%CHOICE%"=="4" set "WHAT=detect"
if "%CHOICE%"=="5" set "WHAT=reinstall"
if "%CHOICE%"=="6" exit /b 0
if "%WHAT%"=="" (
    echo  Please type 1 to 6.
    echo.
    goto :menu
)

:dispatch
if /i "%WHAT%"=="setup" (
    echo  Environment is ready.
    pause
    exit /b 0
)

if /i "%WHAT%"=="reinstall" (
    if exist "%STAMP%" del "%STAMP%"
    echo  Marker cleared. Run run.bat again to reinstall.
    pause
    exit /b 0
)

if /i "%WHAT%"=="web" (
    echo  Starting the leaf check page on http://127.0.0.1:8000
    echo  Close this window, or press Ctrl+C, to stop it.
    echo.
    "%PY%" app.py
    goto :done
)

if /i "%WHAT%"=="rover" (
    echo  Starting the rover bridge on http://127.0.0.1:8001
    echo.
    echo  Before it can reach the ESP32:
    echo    - plug the board in over USB
    echo    - CLOSE the Arduino Serial Monitor, it holds the COM port
    echo.
    echo  If the board is not found, run:   run.bat rover --port COM5
    echo.
    "%PY%" rover_bridge.py %2 %3 %4 %5 %6
    goto :done
)

if /i "%WHAT%"=="sim" (
    echo  Starting the rover bridge with a SIMULATED rover - no board needed.
    echo  http://127.0.0.1:8001
    echo.
    "%PY%" rover_bridge.py --simulate %2 %3 %4 %5
    goto :done
)

if /i "%WHAT%"=="detect" (
    echo.
    if "%~2"=="" (
        set "FOLDER="
        set /p "FOLDER=  Folder of photos (Enter for to_detect): "
        if "!FOLDER!"=="" set "FOLDER=to_detect"
    ) else (
        set "FOLDER=%~2"
    )
    echo.
    echo  Reading !FOLDER!, writing annotated copies to detected\
    "%PY%" detect.py "!FOLDER!" --out detected --no-show
    echo.
    pause
    goto :done
)

echo  Do not know how to run "%WHAT%".
echo  Try:  run.bat web ^| rover ^| sim ^| detect ^| setup
pause
exit /b 1

:done
echo.
echo  Stopped.
pause
endlocal
