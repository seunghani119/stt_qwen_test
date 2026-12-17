@echo off
chcp 65001 >nul
cd /d "%~dp0"
set SERVER=100.117.43.44
if exist .venv\ready goto run
echo 처음 한 번만 필요한 것을 설치합니다...
py -3 -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install -q -r requirements.txt || goto fail
echo ok> .venv\ready
:run
.venv\Scripts\python.exe client.py --server %SERVER% %*
pause
exit /b
:fail
echo 설치하지 못했습니다. Python이 깔려 있는지 확인하세요: https://www.python.org/downloads/
pause
