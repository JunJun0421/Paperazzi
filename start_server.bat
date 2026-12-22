@echo off
rem Paperazzi-9B (Q4_K_M, 5.8 GB) on llama.cpp: about 6.7 GB VRAM, thinking mode off.
cd /d "%~dp0"
tools\llama.cpp\llama-server.exe ^
  -m models\paperazzi-9b-Q4_K_M.gguf ^
  --alias paperazzi ^
  -ngl 99 ^
  -c 16384 ^
  -fa on ^
  --jinja ^
  --chat-template-kwargs "{\"enable_thinking\": false}" ^
  --host 127.0.0.1 --port 8080
