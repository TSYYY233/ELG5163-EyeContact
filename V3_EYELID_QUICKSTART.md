# V1, V2 and V3 eye correction

The three correction methods are in the same directory:

| Version | File | Main behavior |
|---|---|---|
| V1 | `vision.py` | Smooth elliptical warp with a larger correction range |
| V2 | `vision_v2.py` | Smaller support and a displacement cap |
| V3 | `vision_v3.py` | Estimated upper/lower contours and limits on local stretch |

The earlier `V3_QUICKSTART.md` describes the localizer and benchmark extension. This page describes the new **V3 correction warp**. Its results use `results_lid_v3/`, so the existing `results_v3/` stays separate.

## Compare all three

From the repository root, with Python 3.12:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 download_columbia.py
py -3.12 paired_experiment.py
py -3.12 v2_experiment.py
py -3.12 v3_experiment.py
```

Each local comparison has five columns: **Reference / Input / V1 / V2 / V3**. Open `results_lid_v3/comparisons_01.png` and the following pages to review every pair. `contours_01.png` and the following pages show estimated boundaries. Red lines are estimates, not human annotations. Green boxes indicate processing; orange boxes indicate a skipped eye.

To compare another prepared set:

```powershell
py -3.12 v3_experiment.py --source results_holdout --out results_lid_v3/old_holdout
```

The source must contain `pairs/CASE/input.png`, `reference.png`, and `boxes.json`, as produced by the original paired experiments. Original V1/V2 images are checked for exact reproduction when saved copies are present. V3 no-ops remain in the comparison.

To repeat the recorded additional-subject experiment:

```powershell
py -3.12 v3_new_subjects.py
```

This downloads 24 images from the original Columbia archive. It selects the first eight sorted subjects outside both original splits, before considering image content. Each direct-gaze reference is paired with vertical gaze at -10 and +10 degrees. Both views need two plausible eye boxes, successful lower-face registration, and a reference center inside the common source ROI. Rejected pairs are recorded locally before correction. Re-running this split is reproduction, not a fresh test for tuning.

## Webcam controls

```powershell
py -3.12 webcam_demo.py
```

Look directly at the camera and press **C** to calibrate. Use **2 = V1**, **3 = V2**, **4 = fast V2**, and **5 = V3**. Press **S** to save all methods for the same frame. The existing default remains fast V2. V3's webcam path has been checked with recorded frames; new live-video performance and stability have not been measured.

## Recorded results

V3 settings were fixed after inspecting 33 development pairs. The additional test used eight subjects excluded from both earlier splits. Of 16 candidate pairs, one failed reference-center quality control before any method output was generated. All methods use the remaining 15 pairs and identical calibration.

| Method | Development projection proxy | Additional-subject projection proxy |
|---|---:|---:|
| Input | 0.04111 | 0.04907 |
| V1 | 0.02924 | 0.02862 |
| V2 | 0.03310 | 0.03758 |
| V3 | 0.03412 | 0.04113 |

Lower is better. The proxy is mean vertical center offset divided by eye ROI height. It uses dark-pixel projections, not human gaze labels or gaze angles. See [development summary](results_lid_v3/development_summary.json) and [additional-subject summary](results_lid_v3/new_subject_summary.json).

![V1, V2 and V3 aggregate comparison](results_lid_v3/aggregate_comparison.png)

V3 processed 25 of 30 eyes in the additional test. Four shifts were too small or too restricted; one contour estimate failed. The changed ROI pixel fraction was 9.72% for V3, 12.42% for V2, and 25.71% for V1. Less pixel change does not establish higher naturalness. V3's sampled inverse vertical derivative stayed approximately between 0.55 and 1.45 in these outputs; that is a numerical constraint, not proof of anatomically correct rendering.

**V3 did not outperform V2 on the position proxy.** It is a more conservative alternative for studying the trade-off between correction range and deformation. It is not a validated replacement for V2.

## How V3 works and where it fails

V3 estimates two signed-edge paths above and below the original gradient center, then fits simple curved boundaries. Its displacement falls to zero near those estimated boundaries. A smooth interior weight and sampled derivative limits restrict local stretching. Weak boundaries or insufficient displacement produce a no-op.

The contours can follow an iris edge, eyelash, or glasses frame. The iris may still compress, and reducing movement leaves more gaze offset. This remains a 2D warp; it does not reconstruct hidden eyeball or sclera content. There are no new human center labels, blinded naturalness ratings, or temporal-video validation for this version. The effects of smaller movement and contour constraints have not been isolated by a matched-displacement ablation.

The images are Columbia public research data, not team-captured webcam footage. Obtain them from the [original provider](https://ceal.cs.columbia.edu/columbiagaze/) and follow its terms. Raw faces, individual CSVs, comparison crops, and webcam captures stay local. The public repository includes only code and aggregate measurements for this addition.
