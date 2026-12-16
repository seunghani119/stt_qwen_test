@echo off
chcp 65001 >nul
cd /d "%~dp0"
set HOST=
for /f %%i in ('""%ProgramFiles%\Tailscale\tailscale.exe" ip -4"') do set HOST=%%i
if "%HOST%"=="" (
  echo Tailscale 주소를 찾지 못했습니다. Tailscale이 켜져 있는지 확인하세요.
  pause
  exit /b 1
)
echo 이 PC의 Tailscale 주소: %HOST%
"..\.venv\Scripts\python.exe" server.py --host %HOST% %*
pause
