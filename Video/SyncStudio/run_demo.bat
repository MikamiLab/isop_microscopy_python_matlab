@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if errorlevel 1 goto directory_error
if not exist ".venv\Scripts\python.exe" goto missing_environment
if exist "demo\demo_project.json" goto open_demo
echo Generating the synthetic demonstration videos and project.
".venv\Scripts\python.exe" "create_demo.py"
if errorlevel 1 goto missing_demo
:open_demo
set "PYTHONUNBUFFERED=1"
echo Opening the synthetic demonstration project.
echo This demo uses no experimental data.
".venv\Scripts\python.exe" -u "studio.py" --project "%~dp0demo\demo_project.json"
set "STUDIO_EXIT=%ERRORLEVEL%"
if "%STUDIO_EXIT%"=="0" exit /b 0
echo ERROR: The demo stopped with exit code %STUDIO_EXIT%.
echo Copy the complete error text above when reporting a problem.
pause
exit /b %STUDIO_EXIT%

:missing_environment
echo ERROR: Run setup_windows.bat first.
pause
exit /b 1

:missing_demo
echo ERROR: demo\demo_project.json was not found.
echo Generate the demo with:
echo .venv\Scripts\python.exe create_demo.py
pause
exit /b 1

:directory_error
echo ERROR: Cannot access the studio folder.
pause
exit /b 1
