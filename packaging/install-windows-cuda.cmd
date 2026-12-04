@echo off
setlocal
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
"%~dp0uv.exe" pip install --python "%~dp0python\python.exe" --reinstall-package torch -r "%~dp0windows-cuda.txt"
if errorlevel 1 exit /b %ERRORLEVEL%
"%~dp0uv.exe" pip check --python "%~dp0python\python.exe"
if errorlevel 1 exit /b %ERRORLEVEL%
"%~dp0python\python.exe" -c "import torch; assert torch.version.cuda == '13.2', torch.__version__; print(f'PyTorch {torch.__version__}; GPU visible: {torch.cuda.is_available()}')"
exit /b %ERRORLEVEL%
