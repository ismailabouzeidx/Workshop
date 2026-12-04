@echo off
setlocal
set "WORKSHOP_ROOT=%~dp0"
if not defined WORKSHOP_DATA set "WORKSHOP_DATA=%LOCALAPPDATA%\Workshop"
if not defined WORKSHOP_MATERIALS set "WORKSHOP_MATERIALS=%WORKSHOP_ROOT%materials"
set "WORKSHOP_RUNTIME_MANIFESTS="
set "PYTHONHOME="
set "PYTHONPATH=%WORKSHOP_ROOT%backend"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
if /i "%~1"=="--self-test" (
    "%WORKSHOP_ROOT%python\python.exe" -m workshop.self_test %*
) else (
    "%WORKSHOP_ROOT%python\python.exe" -m workshop.desktop %*
)
exit /b %ERRORLEVEL%
