@echo off
rem Paperazzi one-time setup: Python deps, llama.cpp (CUDA), BabelDOC, and the model (about 7 GB of downloads).
setlocal
cd /d "%~dp0"
set LLAMA_TAG=b13435
set LLAMA_CUDA=13.5
set HF_REPO=junjun421/Paperazzi-9B-GGUF
set MODEL_FILE=paperazzi-9b-Q4_K_M.gguf

where uv >nul 2>nul
if errorlevel 1 (
  echo [1/4] Installing uv...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

echo [1/4] Installing Python packages...
uv sync || goto fail

if exist tools\llama.cpp\llama-server.exe (
  echo [2/4] llama.cpp already installed
) else (
  echo [2/4] Downloading llama.cpp %LLAMA_TAG% CUDA %LLAMA_CUDA% ^(about 650 MB^)...
  mkdir tools\llama.cpp 2>nul
  call :fetch llama-%LLAMA_TAG%-bin-win-cuda-%LLAMA_CUDA%-x64.zip "%TEMP%\llama-%LLAMA_TAG%-cuda-%LLAMA_CUDA%.zip" || goto fail
  call :fetch cudart-llama-bin-win-cuda-%LLAMA_CUDA%-x64.zip "%TEMP%\cudart-llama-cuda-%LLAMA_CUDA%.zip" || goto fail
  rem use the Windows bsdtar, which reads zip files; a GNU tar from Git would treat C: as a remote host
  "%SystemRoot%\System32\tar.exe" -xf "%TEMP%\llama-%LLAMA_TAG%-cuda-%LLAMA_CUDA%.zip" -C tools\llama.cpp || goto fail
  "%SystemRoot%\System32\tar.exe" -xf "%TEMP%\cudart-llama-cuda-%LLAMA_CUDA%.zip" -C tools\llama.cpp || goto fail
  del "%TEMP%\llama-%LLAMA_TAG%-cuda-%LLAMA_CUDA%.zip" "%TEMP%\cudart-llama-cuda-%LLAMA_CUDA%.zip"
)

if exist tools\babeldoc\.venv\Scripts\babeldoc.exe (
  echo [3/4] BabelDOC already installed
) else (
  echo [3/4] Installing BabelDOC 0.8.2 for PDF translation...
  uv venv tools\babeldoc\.venv --python 3.12 || goto fail
  uv pip install --python tools\babeldoc\.venv\Scripts\python.exe BabelDOC==0.8.2 || goto fail
)

if exist models\%MODEL_FILE% (
  echo [4/4] Model already downloaded
) else (
  echo [4/4] Downloading the model from Hugging Face ^(5.8 GB^)...
  uv run hf download %HF_REPO% %MODEL_FILE% --local-dir models || goto fail
)

echo.
echo Setup complete. Double-click start_webui.bat to start translating.
pause
exit /b 0

:fetch
rem download %1 from the llama.cpp release into %2, reusing a finished earlier download
if exist "%~2" exit /b 0
curl -L --fail -# -o "%~2.part" https://github.com/ggml-org/llama.cpp/releases/download/%LLAMA_TAG%/%~1 || exit /b 1
move /y "%~2.part" "%~2" >nul
exit /b 0

:fail
echo.
echo Setup failed, see the message above.
pause
exit /b 1
