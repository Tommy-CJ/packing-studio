@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "CONDA_LAUNCHER="
for /f "delims=" %%F in ('where conda.bat 2^>nul') do if not defined CONDA_LAUNCHER set "CONDA_LAUNCHER=%%F"
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3") do (
    if not defined CONDA_LAUNCHER if exist "%%~D\condabin\conda.bat" set "CONDA_LAUNCHER=%%~D\condabin\conda.bat"
)
if not defined CONDA_LAUNCHER (
    echo Conda was not found. See README.md for setup instructions.
    pause
    exit /b 1
)

set "ENV_NAME=packing-studio"
for /f "tokens=1" %%E in ('call "%CONDA_LAUNCHER%" env list') do if /i "%%E"=="learning3d" set "ENV_NAME=learning3d"

call "%CONDA_LAUNCHER%" run --no-capture-output -n "%ENV_NAME%" python -m packing_studio %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" (
    echo Packing Studio could not start. See README.md for environment setup.
    pause
)
popd
exit /b %RESULT%
