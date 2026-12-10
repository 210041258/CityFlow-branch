@echo off
setlocal
cd /d "%~dp0"

if not exist "pyproject.toml" (
    echo ERROR: pyproject.toml was not found. Run this script from the CityFlow source tree.
    exit /b 1
)

where python >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python was not found on PATH.
    exit /b 1
)

python -m pip --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: pip is unavailable for the Python interpreter on PATH.
    exit /b 1
)

echo Installing CityFlow into the Python environment selected by PATH...
if defined MAX_JOBS echo MAX_JOBS is set; the build will validate the requested job limit.
python -m pip install .
if errorlevel 1 (
    echo ERROR: CityFlow installation failed.
    echo Check that Visual Studio C++ Build Tools are installed and review the build output above.
    exit /b 1
)

echo CityFlow installed successfully.
exit /b 0
