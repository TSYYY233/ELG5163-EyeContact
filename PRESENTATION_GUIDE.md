# V3 presentation guide — keep the story simple

Main deck: ELG5163_Presentation.pptx (17 slides). Previous full V2 deck is in backup_v2. Confirm the actual class time limit and team names before presenting. The suggested pacing is not an official course requirement.

## Core story (two contributions)
- Fast eye-center localization: same gradient score, fewer candidates. Present the 15.8x localizer speed improvement alongside the 2.16 percentage-point conditional accuracy cost, then distinguish this from full pipeline timing.
- Bounded correction: V1 moves eyes more but bends surrounding features; V2 limits the displacement and protects surrounding pixels. Two offset proxies are not manual gaze truth.

## Slide-by-slide
1. Introduce the team and project.
2. Motivation and related work: stereo and RGB-D are different hardware, not direct numerical baselines.
3. Four-stage pipeline: detect, localize, calibrate, warp.
4. Five localizers: simple baselines first, then gradient methods.
5. Explain grid diagram: scan every point versus stride 3, then refine nearby.
6. Explain emax: both eyes must be accurate. 1221 test images, 924 accepted. Conditional versus all-input success.
7. Accuracy and time: 75.43% vs 73.27%; 6.591 vs 0.418 ms per eye. Avoid claiming exact equivalence.
8. Ablation: 6.350 -> 3.265 -> 0.409 ms; both float32 and search matter.
9. Robustness: fixed ROIs isolate localization; noise damages detector coverage.
10. Optional slide if time: detector-only smoothing improves noisy-image full-pipeline success, exploratory.
11. Published Timm & Barth accuracy provides context; our ROI and data protocol differ.
12. Correction: reference-current offset, fixed, V1, hard, V2, fast V2.
13. Explain the failure: V1 bends eyeglasses; V2 reduces visible bending, not perfect. Participant photographs are omitted in the public deck.
14. Held-out correction: template and projection proxies both support some correction but differ in ranking. Hard mask can score well while visibly distorting.
15. V2 preserves surrounding pixels; still-frame processing 24.90 -> 12.86 ms on successful frames. No claimed live FPS.
16. Limitations: no human labels of corrected images, not actual webcam experiment, registration and detection failure, no temporal validation.
17. References and actual team contributions.

## Q&A
- Why use emax? A video call needs both eyes to work; per-eye mean can hide one failed eye.
- Why is the speed improvement not 15.8x for the whole pipeline? Detection, preprocessing and remap still cost time.
- Why not compare directly with published Timm scores? Different ROIs, image split and postprocessing. We compare our methods under identical conditions and report literature separately.
- Why can hard mask have the lowest proxy? A proxy measures center/texture location, not visual seams or perceptual realism.
- What is original? Comparative design and practical adaptations (coarse-to-fine search and constrained warp) in the specific pipeline, not inventing those general concepts.
- What would improve credibility? Manual iris annotation by independent teammates, real webcam pairs and human naturalness scoring.
- What about contributions? State only actual work performed and verified by each member. 

## Recommended rehearsal
Keep slides 8, 10 and 11 concise; prioritize slides 7, 13, 14, 15. The detailed research evidence is in RESEARCH_SUPPORT.md. Use the webcam demo only after testing it with a consenting participant. Do not read this guide verbatim.
