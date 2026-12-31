@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  python -m venv .venv
  if errorlevel 1 goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import PIL,tkinter" 2>nul
if errorlevel 1 (
  "%PY%" -m pip install "Pillow>=10"
  if errorlevel 1 goto fail
)
if not exist .work\deskdive\target\debug\deskmate.exe (
  where git >nul || goto tools
  where cargo >nul || goto tools
  where tar >nul || goto tools
  "%PY%" -B build_console.py --app
  if errorlevel 1 goto fail
)
"%PY%" -B desktop.py %*
if errorlevel 1 goto fail
exit /b 0
:tools
echo Install Git, tar, Python 3.12 with Tcl/Tk and Rust with a matching C linker. See README.md.
:fail
echo DeskMate could not launch. Check the diagnostics above.
pause
exit /b 1
