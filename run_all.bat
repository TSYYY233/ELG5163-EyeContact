@echo off
cd /d "%~dp0"
py -3.12 experiment.py || exit /b 1
py -3.12 paired_experiment.py || exit /b 1
py -3.12 validate.py || exit /b 1
py -3.12 v2_experiment.py || exit /b 1
py -3.12 holdout_experiment.py || exit /b 1
call run_v3.bat
exit /b %errorlevel%
