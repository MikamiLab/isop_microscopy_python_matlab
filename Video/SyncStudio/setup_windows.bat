@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if errorlevel 1 goto directory_error

echo Sync Studio - local environment setup
echo Supported: 64-bit Python 3.10, 3.11, 3.12, or 3.13.
echo Packages will be installed only in this folder's .venv.
echo Internet access is needed for the first installation.
echo.

if exist ".venv\Scripts\python.exe" goto validate_existing
if exist ".venv" goto invalid_environment

set "STUDIO_PY="
where py >nul 2>nul
if errorlevel 1 goto try_python

py -3.12 -c "import sys,struct;sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) and struct.calcsize('P')==8 else 1)" >nul 2>nul
if not errorlevel 1 set "STUDIO_PY=py -3.12"
if defined STUDIO_PY goto make_environment
py -3.11 -c "import sys,struct;sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) and struct.calcsize('P')==8 else 1)" >nul 2>nul
if not errorlevel 1 set "STUDIO_PY=py -3.11"
if defined STUDIO_PY goto make_environment
py -3.13 -c "import sys,struct;sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) and struct.calcsize('P')==8 else 1)" >nul 2>nul
if not errorlevel 1 set "STUDIO_PY=py -3.13"
if defined STUDIO_PY goto make_environment
py -3.10 -c "import sys,struct;sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) and struct.calcsize('P')==8 else 1)" >nul 2>nul
if not errorlevel 1 set "STUDIO_PY=py -3.10"
if defined STUDIO_PY goto make_environment

:try_python
where python >nul 2>nul
if errorlevel 1 goto no_python
python -c "import sys,struct;sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) and struct.calcsize('P')==8 else 1)" >nul 2>nul
if errorlevel 1 goto no_python
set "STUDIO_PY=python"

:make_environment
echo Creating .venv with %STUDIO_PY% ...
%STUDIO_PY% -m venv ".venv"
if errorlevel 1 goto install_error

:validate_existing
".venv\Scripts\python.exe" -c "import sys,struct;sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) and struct.calcsize('P')==8 else 1)"
if errorlevel 1 goto invalid_environment

echo Installing the versions listed in requirements.txt ...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r "requirements.txt"
if errorlevel 1 goto install_error
".venv\Scripts\python.exe" -c "import numpy,cv2,PySide6;print('numpy',numpy.__version__);print('OpenCV',cv2.__version__);print('PySide6',PySide6.__version__)"
if errorlevel 1 goto install_error
echo.
".venv\Scripts\python.exe" -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"
if errorlevel 1 goto install_error
echo Setup completed. Next: double-click run_studio.bat.
echo Optional: double-click verify_install.bat to run the included checks.
pause
exit /b 0

:no_python
echo ERROR: No supported 64-bit Python installation was found.
echo Install 64-bit Python 3.12 from https://www.python.org/downloads/windows/
echo Include the Python launcher during installation, then run this file again.
echo Existing Python installations and system packages were not changed.
pause
exit /b 1

:invalid_environment
echo ERROR: The existing .venv is incomplete or uses unsupported Python.
echo This script will not remove or overwrite that environment automatically.
echo Rename this folder's .venv, or extract the studio into a new folder.
echo Then run setup_windows.bat again.
pause
exit /b 1

:install_error
echo.
echo ERROR: Setup did not finish. Read the error above.
echo Check your internet connection, free disk space, and Python version.
echo You may run setup_windows.bat again to retry the package installation.
echo Do not run the studio until setup finishes successfully.
pause
exit /b 1

:directory_error
echo ERROR: Cannot access the studio folder.
pause
exit /b 1
