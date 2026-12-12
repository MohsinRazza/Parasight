@echo off
setlocal enableextensions
title Parasight - Parallel GPU Image Processing (CS-424)

set "REPO_URL=https://github.com/MohsinRazza/Parasight.git"
set "REPO_DIR=Parasight"
set "PORT=3000"
set "READY_FILE=.parasight_ready_v3"
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"

echo ========================================================
echo   Parasight Launcher (Parallel GPU Image Processing)
echo ========================================================
echo.

:: ---------------------------------------------------------
:: 1. Locate existing repo OR clone on first standalone run
:: ---------------------------------------------------------
if exist "%SCRIPT_DIR%\server.js" (
    set "APP_DIR=%SCRIPT_DIR%"
    goto :CHECK_NODE
)

if exist "%SCRIPT_DIR%\%REPO_DIR%\server.js" (
    set "APP_DIR=%SCRIPT_DIR%\%REPO_DIR%"
    goto :CHECK_NODE
)

echo [1/3] Project repository not found locally.
where git >nul 2>nul
if errorlevel 1 (
    echo.
    echo [ERROR] Git is not installed or not in PATH.
    echo Please install Git for Windows from: https://git-scm.com/download/win
    echo Then run start.bat again.
    echo.
    pause
    exit /b 1
)

if exist "%SCRIPT_DIR%\%REPO_DIR%" (
    echo [WARN] Found incomplete "%REPO_DIR%" folder without server.js. Removing it...
    rmdir /s /q "%SCRIPT_DIR%\%REPO_DIR%"
)

echo [1/3] Cloning %REPO_URL% ...
git clone "%REPO_URL%" "%SCRIPT_DIR%\%REPO_DIR%"
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to clone the repository from GitHub.
    echo Check your internet connection and verify access to:
    echo   %REPO_URL%
    echo.
    pause
    exit /b 1
)
set "APP_DIR=%SCRIPT_DIR%\%REPO_DIR%"

:CHECK_NODE
cd /d "%APP_DIR%"
if errorlevel 1 (
    echo [ERROR] Could not enter directory: "%APP_DIR%"
    pause
    exit /b 1
)

where node >nul 2>nul
if errorlevel 1 (
    echo.
    echo [ERROR] Node.js is not installed or not in PATH.
    echo Please install Node.js LTS from: https://nodejs.org/
    echo Restart your terminal/PC after installation, then run start.bat again.
    echo.
    pause
    exit /b 1
)

:: Allow forcing re-setup via: start.bat --repair
if /I "%~1"=="--repair" (
    if exist "%APP_DIR%\%READY_FILE%" del /f /q "%APP_DIR%\%READY_FILE%" >nul 2>nul
)

:: ---------------------------------------------------------
:: 2. Skip setup on subsequent launches once already ready
:: ---------------------------------------------------------
if exist "%APP_DIR%\%READY_FILE%" goto :START_SERVER

echo [2/3] Setting up / verifying dependencies...

if exist "%APP_DIR%\package-lock.json" (
    where npm >nul 2>nul
    if not errorlevel 1 call npm install --no-audit --no-fund >nul 2>nul
)

:: Detect a real Python 3 interpreter (avoid Microsoft Store stub)
set "PY_EXE="
for /f "delims=" %%P in ('python -c "import sys; print(sys.executable if sys.version_info[0]>=3 else '')" 2^>nul') do set "PY_EXE=%%P"
if defined PY_EXE if exist "%PY_EXE%" goto :SETUP_PYTHON

set "PY_EXE="
for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable if sys.version_info[0]>=3 else '')" 2^>nul') do set "PY_EXE=%%P"
if defined PY_EXE if exist "%PY_EXE%" goto :SETUP_PYTHON

echo.
echo [ERROR] Python 3 (3.10 - 3.12 recommended) was not detected on this PC.
echo         Parasight runs all image processing on the Python backend server.
echo         Please install Python from https://www.python.org/downloads/
echo         Make sure to check "Add python.exe to PATH", then run start.bat again.
echo.
pause
exit /b 1

:SETUP_PYTHON
echo [2/3] Setting up Python backend environment (.venv)...
if not exist "%APP_DIR%\.venv\Scripts\python.exe" (
    "%PY_EXE%" -m venv "%APP_DIR%\.venv"
    if errorlevel 1 (
        echo [WARN] Failed to create .venv; falling back to global Python "%PY_EXE%".
        set "VENV_PY=%PY_EXE%"
        goto :INSTALL_PY_PKGS
    )
)
set "VENV_PY=%APP_DIR%\.venv\Scripts\python.exe"

:INSTALL_PY_PKGS
echo [2/3] Installing core Python packages (OpenCV, NumPy)...
"%VENV_PY%" -m pip install --upgrade pip >nul 2>nul
"%VENV_PY%" -m pip install opencv-python numpy
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install opencv-python / numpy via pip.
    echo Check your internet connection or Python installation and re-run start.bat.
    echo.
    pause
    exit /b 1
)

echo [2/3] Installing ModernGL (Server Integrated GPU OpenGL)...
"%VENV_PY%" -m pip install moderngl
if errorlevel 1 (
    echo [WARN] ModernGL installation failed; OpenCV CPU and NVIDIA CUDA will still work.
)

:: Locate nvidia-smi across PATH, System32, and Program Files
set "NVIDIA_SMI="
where nvidia-smi >nul 2>nul
if not errorlevel 1 (
    for /f "delims=" %%N in ('where nvidia-smi 2^>nul') do (
        if not defined NVIDIA_SMI set "NVIDIA_SMI=%%N"
    )
)
if not defined NVIDIA_SMI if exist "%SystemRoot%\System32\nvidia-smi.exe" set "NVIDIA_SMI=%SystemRoot%\System32\nvidia-smi.exe"
if not defined NVIDIA_SMI if exist "%ProgramFiles%\NVIDIA Corporation\NVSMI\nvidia-smi.exe" set "NVIDIA_SMI=%ProgramFiles%\NVIDIA Corporation\NVSMI\nvidia-smi.exe"

set "HAS_NVIDIA="
if defined NVIDIA_SMI (
    "%NVIDIA_SMI%" >nul 2>nul
    if not errorlevel 1 set "HAS_NVIDIA=1"
)
if not defined HAS_NVIDIA (
    for /f "delims=" %%G in ('powershell -NoProfile -Command "Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA' } | Select-Object -First 1 -ExpandProperty Name" 2^>nul') do (
        if not "%%G"=="" set "HAS_NVIDIA=1"
    )
)

if not defined HAS_NVIDIA (
    echo [INFO] No NVIDIA GPU detected on this PC; skipping PyTorch CUDA install.
    echo        Parasight will run on Server OpenCV CPU and Integrated GPU ^(if supported^).
    goto :MARK_READY
)

if /I "%~1"=="--skip-cuda" (
    echo [INFO] Skipping PyTorch CUDA install ^(--skip-cuda^).
    goto :MARK_READY
)

:: Check NVIDIA Compute Capability first to avoid multi-GB downloads on legacy Kepler/Fermi GPUs
set "CUDA_CAP_OK=1"
if defined NVIDIA_SMI (
    for /f "delims=" %%C in ('"%NVIDIA_SMI%" --query-gpu=compute_cap --format=csv,noheader 2^>nul') do (
        powershell -NoProfile -Command "if ([double]'%%C' -lt 5.0) { exit 1 } else { exit 0 }" >nul 2>nul
        if errorlevel 1 set "CUDA_CAP_OK=0"
    )
)
if "%CUDA_CAP_OK%"=="0" (
    echo.
    echo [WARN] Legacy NVIDIA GPU ^(Compute Capability ^< 5.0, e.g. GT 710/730^) detected.
    echo        PyTorch 2.x dropped CUDA support for Kepler/Fermi architectures.
    echo        Skipping multi-GB PyTorch CUDA download; starting with CPU / Integrated GPU.
    echo.
    goto :MARK_READY
)

echo [2/3] NVIDIA GPU detected! Checking PyTorch CUDA support...
"%VENV_PY%" -c "import torch; assert torch.cuda.is_available()" >nul 2>nul
if not errorlevel 1 (
    echo [OK] PyTorch CUDA is already ready.
    goto :PRINT_CUDA_DEVICE
)

:: Try cu124 first, then fall back to cu121 and cu118 for older NVIDIA drivers
for %%W in (cu124 cu121 cu118) do (
    echo [2/3] Trying PyTorch CUDA wheel [%%W]...
    "%VENV_PY%" -m pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/%%W
    if not errorlevel 1 (
        "%VENV_PY%" -c "import torch; assert torch.cuda.is_available()" >nul 2>nul
        if not errorlevel 1 (
            echo [OK] PyTorch CUDA [%%W] verified!
            goto :PRINT_CUDA_DEVICE
        )
    )
)

echo.
echo [WARN] An NVIDIA GPU was found, but PyTorch CUDA could not initialize it.
if defined NVIDIA_SMI "%NVIDIA_SMI%" --query-gpu=name,driver_version,memory.total --format=csv,noheader
"%VENV_PY%" -c "import torch; print('       torch:', torch.__version__, 'cuda_built:', torch.version.cuda, 'available:', torch.cuda.is_available())" 2>nul
echo        Server OpenCV CPU and Integrated GPU ^(if supported^) will continue to work.
echo.
goto :MARK_READY

:PRINT_CUDA_DEVICE
"%VENV_PY%" -c "import torch; print('       CUDA GPU:', torch.cuda.get_device_name(0), '| PyTorch', torch.__version__)" 2>nul

:MARK_READY
if exist "%APP_DIR%\.parasight_ready" del /f /q "%APP_DIR%\.parasight_ready" >nul 2>nul
echo setup_complete> "%APP_DIR%\%READY_FILE%"
echo [OK] Setup complete! Starting Parasight server...

:: ---------------------------------------------------------
:: 3. Start Server (immediately after setup & on subsequent runs)
:: ---------------------------------------------------------
:START_SERVER
echo.
netstat -ano | findstr ":%PORT% " | findstr "LISTENING" >nul 2>nul
if not errorlevel 1 (
    echo [INFO] Parasight is already running on http://localhost:%PORT%
    start "" http://localhost:%PORT%
    exit /b 0
)

echo [3/3] Starting Parasight server at http://localhost:%PORT% ...
echo       Keep this window open while using the app. Press Ctrl+C to stop.
echo.
start "" /b cmd /c "ping -n 3 127.0.0.1 >nul & start http://localhost:%PORT%"
node server.js
if errorlevel 1 (
    echo.
    echo [ERROR] Parasight server stopped unexpectedly. See error details above.
    echo.
    pause
    exit /b 1
)

endlocal
