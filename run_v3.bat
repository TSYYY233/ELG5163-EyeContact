@echo off
cd /d "%~dp0"
py -3.12 localization_v3_experiment.py || exit /b 1
py -3.12 search_ablation.py || exit /b 1
py -3.12 correction_v3_experiment.py || exit /b 1
py -3.12 end_to_end_benchmark.py || exit /b 1
py -3.12 detector_preprocess.py || exit /b 1
py -3.12 make_research_notes.py || exit /b 1
py -3.12 make_presentation_v3.py || exit /b 1
py -3.12 webcam_demo.py --offline 0016_+10 || exit /b 1
echo All V3 offline steps passed.
