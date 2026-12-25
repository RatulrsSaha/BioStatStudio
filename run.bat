@echo off
setlocal
cd /d "%~dp0"
title BioStat Studio
echo ============================================================
echo  BioStat Studio
echo ============================================================
echo.

rem ---------------------------------------------------------------
rem  No brackets, no delayed expansion: this file keeps working even
rem  if the line endings are changed by git or by an editor.
rem ---------------------------------------------------------------

rem ---- 1. is the whole app here? --------------------------------
if not exist "biostat\__init__.py" goto no_folder
if not exist "requirements.txt" goto no_folder

rem ---- 2. find Python ------------------------------------------
set "PY="
for /f "delims=" %%I in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%I"
if defined PY goto got_python

for /f "delims=" %%I in ('python -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%I"
if not defined PY goto look_around
rem the Microsoft Store placeholder is not a real Python
echo "%PY%" | find /i "WindowsApps" >nul
if errorlevel 1 goto got_python
set "PY="

:look_around
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if defined PY goto got_python
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if defined PY goto got_python
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if defined PY goto got_python
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if defined PY goto got_python
if exist "%USERPROFILE%\miniconda3\python.exe" set "PY=%USERPROFILE%\miniconda3\python.exe"
if defined PY goto got_python
if exist "C:\ProgramData\anaconda3\python.exe" set "PY=C:\ProgramData\anaconda3\python.exe"
if defined PY goto got_python
goto no_python

:got_python
echo Python: %PY%
"%PY%" -c "import sys;raise SystemExit(0 if sys.version_info>=(3,11) else 1)"
if errorlevel 1 goto old_python

rem ---- 3. the libraries ----------------------------------------
set "VPY=%~dp0.venv\Scripts\python.exe"
if exist "%VPY%" goto use_venv

"%PY%" -c "import PySide6,matplotlib,scipy,pandas,numpy,statsmodels,pingouin,scikit_posthocs,openpyxl,plotly" >nul 2>&1
if errorlevel 1 goto make_venv
goto add_seaborn

:use_venv
set "PY=%VPY%"
"%PY%" -c "import PySide6,matplotlib,scipy,pandas,numpy,statsmodels,pingouin,scikit_posthocs,openpyxl,plotly" >nul 2>&1
if errorlevel 1 goto install_libs
goto add_seaborn

:add_seaborn
rem seaborn only adds graph templates, so a failure here is not fatal
"%PY%" -c "import seaborn" >nul 2>&1
if errorlevel 1 "%PY%" -m pip install --quiet "seaborn>=0.13"
goto start_app

:make_venv
echo.
echo First run: setting up BioStat Studio.
echo It downloads about 600 MB and takes 5 to 15 minutes. One time only.
echo Everything goes in a .venv folder here. Nothing else on this
echo computer is changed, and deleting this folder removes it all.
echo.
"%PY%" -m venv "%~dp0.venv"
if errorlevel 1 goto venv_failed
set "PY=%VPY%"

:install_libs
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 goto pip_failed
echo.
echo Setup finished.
echo.

:start_app
echo Starting BioStat Studio...
"%PY%" -m biostat
if errorlevel 1 goto app_failed
exit /b 0

rem ---- things that can go wrong ---------------------------------
:no_folder
echo This file cannot find the rest of the app.
echo.
echo Most likely you opened run.bat straight from the ZIP file.
echo Windows shows a ZIP like a folder, but programs inside it
echo cannot run.
echo.
echo   1. Right-click the ZIP and choose "Extract All..."
echo   2. Open the extracted folder.
echo   3. Double-click run.bat there.
echo.
echo The folder must hold run.bat, requirements.txt and a folder
echo called biostat. If you saved run.bat on its own from a web
echo page, download the whole project instead: use the green Code
echo button on GitHub, then Download ZIP.
goto stop

:no_python
echo Python is not installed on this computer.
echo.
echo   1. Go to https://www.python.org/downloads/
echo   2. Download Python for Windows (3.11 or newer).
echo   3. IMPORTANT: on the first setup screen tick
echo      "Add python.exe to PATH" before you click Install.
echo   4. When it finishes, double-click run.bat again.
echo.
echo If "python" opens the Microsoft Store instead of installing,
echo use the python.org installer above, not the Store version.
goto stop

:old_python
echo This Python is too old for BioStat Studio.
"%PY%" -c "import sys;print('   found: Python '+sys.version.split()[0])"
echo    needed: Python 3.11 or newer
echo.
echo Install a newer Python from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" during setup.
goto stop

:venv_failed
echo The setup folder could not be created.
echo.
echo Common causes:
echo   - the app is in OneDrive, a network drive or Program Files
echo     (move the folder to your Desktop or Documents and retry)
echo   - antivirus software blocked it
echo   - this Python has no "venv" module (Anaconda users: use the
echo     Anaconda Prompt instead)
goto stop

:pip_failed
echo The libraries could not be downloaded. The message above says why.
echo.
echo Common causes:
echo   - no internet connection, or a university or office proxy
echo   - antivirus or a firewall blocking pip
echo.
echo You can try again: run.bat continues where it stopped.
echo Delete the .venv folder first to start the setup over.
goto stop

:app_failed
echo.
echo BioStat Studio stopped with an error. The lines above say why.
echo Copy that message if you want help with it.
goto stop

:stop
echo.
pause
exit /b 1
