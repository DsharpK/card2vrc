@echo off
rem Drop a card PNG on this file, or double-click it to open the window.
chcp 65001 >nul
python "%~dp0kk2vrc.py" %*
if errorlevel 1 pause
