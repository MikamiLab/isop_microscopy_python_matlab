@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if errorlevel 1 goto directory_error
if not exist ".venv\Scripts\python.exe" goto missing_environment
if not exist "studio.py" goto missing_program
set "PYTHONUNBUFFERED=1"
echo Starting Sync Studio. Keep this console open while the studio is running.
".venv\Scripts\python.exe" -u "studio.py" %*
set "STUDIO_EXIT=%ERRORLEVEL%"
if "%STUDIO_EXIT%"=="0" exit /b 0
echo.
echo ERROR: Sync Studio stopped with exit code %STUDIO_EXIT%.
echo Copy the complete error text above when reporting a problem.
pause
exit /b %STUDIO_EXIT%

:missing_environment
echo ERROR: The local Python environment was not found.
echo Run setup_windows.bat first. Nothing has been installed automatically.
pause
exit /b 1

:missing_program
echo ERROR: studio.py was not found. Extract the complete ZIP before running.
pause
exit /b 1

:directory_error
echo ERROR: Cannot access the studio folder.
pause
exit /b 1
