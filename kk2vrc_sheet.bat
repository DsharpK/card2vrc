@echo off
rem Outfit from drawings: kk2vrc_sheet template|draw|build ...  (see README)
chcp 65001 >nul
python "%~dp0kk2vrc_sheet.py" %*
if errorlevel 1 pause
