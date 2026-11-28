# ELG 5163 - Eye-contact enhancement (classical vision)

## Eyelid-constrained V3 correction prototype
The correction methods now sit together: [V1](vision.py), [V2](vision_v2.py), and [V3](vision_v3.py).
See [V3 eyelid quick start](V3_EYELID_QUICKSTART.md) for side-by-side comparisons, recorded test results and limitations. In the webcam demo, key **5** selects this V3; keys 2/3 still select V1/V2. The existing V3 localizer/benchmark package below is separate from the new V3 warp.

## V3 final working package
Start with V3_QUICKSTART.md and RESEARCH_SUPPORT.md. The latter is a detailed, measured research dossier with references, result tables and figures for writing the final report. The main deck is ELG5163_Presentation.pptx (17 slides). Run run_v3.bat to repeat the extended tests, or run_all.bat for full reproduction. V3 adds two simple localizers, coarse-to-fine gradient search, standard worst-eye metrics, detector-only smoothing analysis, a second correction proxy, and measured still-frame latency. Original V1/V2 results and slides are preserved. The sections below document the earlier experiments.

## Run on this Windows PC
Open PowerShell:
```powershell
cd ELG5163-EyeContact
py -3.12 -m pip install -r requirements.txt
py -3.12 experiment.py
py -3.12 paired_experiment.py
py -3.12 validate.py
py -3.12 v2_experiment.py
py -3.12 holdout_experiment.py
# Run the extended tests and generate the final presentation + research dossier.
.\run_v3.bat
py -3.12 webcam_demo.py --offline 0016_+10
```
For the interactive demonstration: `py -3.12 webcam_demo.py`.
Look into the camera and press C to calibrate (median of eight valid frames). Look at the screen, hold your head still, press S to save a pair and five outputs. Press 1/2/3/4 to switch fixed/V1/V2/Fast V2; Fast V2 is the default. Q closes the camera. No uploads, API or cloud processing. Use only with a consenting participant. Offline regression tests have passed; live camera operation still requires a participant.

## Files
- vision.py: shared Haar, projection, gradient and V1 local deformation code.
- vision_v2.py: constrained smooth local deformation, compact support and displacement cap.
- v2_experiment.py: same 33 gaze pairs, V2 compared with all V1 baselines; exterior pixel change and mapping Jacobian checks.
- backup_v1/: original V1 source and slides before the second revision.
- slide_render/: Microsoft PowerPoint-rendered PNG slides and contact sheet.
- experiment.py: seeded BioID localization and controlled brightness/deformation experiments.
- paired_experiment.py: genuine Columbia Gaze pairs, with reference alignment using lower face.
- download_columbia.py: range-downloads deterministic subset of original public archive (18 subjects, three angles each).
- webcam_demo.py: interactive live demonstration and capture.
- make_presentation_v3.py: creates the public presentation from actual aggregate JSON and charts.
- results/: all measurements, charts, examples and individual paired outputs.
- ELG5163_Presentation.pptx: generated from actual results.

## Data provenance
BioID Face Database: https://www.bioid.com/face-database/ ; images and eye position files downloaded from https://ftp.fau.de/pub/facedb/ . The archive contains 1521 grayscale face images, with eye-center coordinates. Original full dataset retained. Seed 5163 selects 300 images without replacement.
Columbia Gaze: https://ceal.cs.columbia.edu/columbiagaze/ ; archive https://ceal.cs.columbia.edu/static/materials/columbiagaze/columbia_gaze_data_set.zip . Smith, Yin, Feiner and Nayar, Gaze Locking, ACM UIST 2013. Noncommercial research only. Sorted subject IDs, every third subject, first 18; head pose 0P, horizontal 0H, vertical -10/0/+10 degrees. Direct reference is 0V. Unlike the proposal's webcam collection, these images use a controlled lab camera; do not describe them as team-collected webcam data.
BioID data are public research images; avoid redistributing raw archives outside allowed use.

## Experimental protocol
BioID: both methods use identical original Haar boxes, and brightness transforms preserve geometry. Count of two detected eyes is coverage, NOT proof of correct eye detections. Error per eye = Euclidean distance to label / manually annotated interocular distance (also eye-box width in CSV). Report mean, median, fraction <=0.1 and measured per-eye time. Do not claim exact reproduction of Zhou & Geng or Timm & Barth; these are simplified implementations inspired by their methods. Artificial illumination tests are intensity changes, not actual environmental changes.
Controlled warp: real BioID images shifted synthetically by 4/9/14% eye ROI height; compare original distorted image, fixed 9% shift, adaptive and hard-mask. Pixel MAE against unmodified reference is reconstruction error, not gaze angle.
Paired Columbia: same subject, matched horizontal/head pose, genuine different vertical gaze. Each face normalized to 384x384, reference translated by ECC on lower face where available, source eye boxes shared across methods. Fixed baseline uses sign of reference offset and 9% eye height; adaptive capped at 18%. Projection localization used to estimate vertical error independently of gradient-based correction, but it is not human-annotated ground truth. Reference and output are compared in the same source ROI. Pixel MAE also influenced by lighting, registration and eyelid motion. Do not claim that percent proxy improvement equals percent perceptual improvement. Report rejected pairs, all cases, best/median/worst selected by metric.
Timing: wall-clock CPU time; separate localization vs paired preprocessing and correction. Includes Python overhead, machine load and startup effects; do not equate timing to verified video FPS.
No deep learning or generative models. Haar is a conventional boosted classifier; all eye localization and deformation use explicit image-processing operations.

## V2 follow-up experiment
V2 uses the original localization, ROI and calibration, but compact support (radius at most 23% of ROI size), smoothstep, displacement limited to 32% of the vertical radius, and identity at the ROI boundary. For all 66 eyes, the sampled vertical mapping derivative remains positive (minimum 0.401). V2 reduces surrounding-pixel changes outside the defined central ellipse relative to V1; this metric is partly a direct consequence of the narrower support, not an independent perceptual score. V2's mean projection proxy is 0.0331 vs V1 0.0292 and no correction 0.0411. Visual inspection of the V1 worst case shows reduced eyeglass-frame bending, not fully natural eye rotation. This is an exploratory follow-up on the same data, not independent held-out validation. Live demonstration defaults to conservative V2, and the previous variant is retained for comparison.

## Held-out validation and manual labeling
holdout_experiment.py selects 18 additional disjoint subjects (54 real images), with frozen V1/V2 parameters; results_holdout/ stores the 33 accepted and 3 rejected pairs. V2 proxy 0.0422 vs input 0.0512 and V1 0.0303. Exterior change 0.0220 vs V1 0.7455 gray levels. V2 improves 24 pairs, worsens 5, and leaves 4 unchanged. This independently repeats the trade-off on new subjects, not an independent gaze annotation. For optional human validation, run `py -3.12 manual_annotation.py --annotator reviewer1`; click image-left and image-right iris centers, Enter to confirm, X if invisible, Q to pause. Run with `--score` afterward. A 48-task manifest has been prepared; no manual labels or human scores exist yet.

## Remaining verification by team
Review actual example images and artifacts; perform real webcam capture with your own consenting teammates and independently annotate iris centers if possible. Confirm slide time requirements and real member names/technical contributions; the abstract contains placeholders. Do not invent team contributions or describe public dataset as self-captured. Final scientific paper intentionally not produced.
