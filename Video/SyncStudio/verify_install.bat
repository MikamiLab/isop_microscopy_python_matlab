@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if errorlevel 1 goto directory_error
if not exist ".venv\Scripts\python.exe" goto missing_environment
echo Checking the Python environment and application imports ...
".venv\Scripts\python.exe" -c "import sys,struct,numpy,cv2,PySide6,imageio_ffmpeg;from PySide6 import QtWidgets;import studio;print('Python:',sys.version);print('Pointer size:',struct.calcsize('P')*8);print('NumPy:',numpy.__version__);print('OpenCV:',cv2.__version__);print('PySide6:',PySide6.__version__);print('Application import: OK')"
if errorlevel 1 goto failed
if not exist "tests" goto missing_tests
echo.
echo Running the included automated tests ...
".venv\Scripts\python.exe" -m unittest discover -s "tests" -v
if errorlevel 1 goto failed
echo.
echo Checks passed. This does not verify the actual AVI/MP4 files or their timing.
pause
exit /b 0

:missing_environment
echo ERROR: Run setup_windows.bat before this check.
pause
exit /b 1

:missing_tests
echo ERROR: The tests folder was not found. Extract the complete ZIP.
pause
exit /b 1

:failed
echo.
echo ERROR: A check failed. Copy the complete error text above.
pause
exit /b 1

:directory_error
echo ERROR: Cannot access the studio folder.
pause
exit /b 1
