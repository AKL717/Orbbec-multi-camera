@echo off
setlocal
cd /d "%~dp0"
set PATH=%~dp0;%PATH%
set OPENCV_VIDEOIO_PRIORITY_MSMF=0
set OPENCV_VIDEOIO_PRIORITY_DSHOW=0
MultiDeviceSyncK4A_ClockSync.exe
pause
