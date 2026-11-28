# V3 quick start

- Main research dossier: RESEARCH_SUPPORT.md (English, generated from verified result files; use as report-writing support).
- Main slides: ELG5163_Presentation.pptx; the private full deck remains with the team.
- Run only V3 with `run_v3.bat`; full reproduction with `run_all.bat`.
- Camera: `py -3.12 webcam_demo.py`. C calibrates; 1 fixed, 2 V1, 3 V2, 4 fast V2 (default); S saves five corrected outputs; Q quits. No camera accessed automatically. Offline: `py -3.12 webcam_demo.py --offline 0016_+10`.
- Aggregate results: results_v3/; V2 development: results/; V2 validation: results_holdout/. Rerun locally for individual records.
- Detector smoothing experiment is separate from primary pipeline; no automatic change to default detector was made.
- Manual annotation: `py -3.12 manual_annotation.py --annotator reviewer1`; a second teammate can use reviewer2. Enter accepts two clicked iris centers; X marks invisible. Then use --score. Do not claim manual scores before a human annotates them.
- Final report is not written. Use measured tables, figures and limitations in RESEARCH_SUPPORT.md. Confirm team contributions and presentation time with course instructions.
