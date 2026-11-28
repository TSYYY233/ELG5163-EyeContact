# Research support report generator: only measured values from CSV/JSON.
from pathlib import Path
import json,platform,sys,csv
import cv2 as cv
import numpy as np
ROOT=Path(__file__).resolve().parent; O=ROOT/'results_v3'
def read(p):return json.loads(p.read_text())
def main():
    L=read(O/'summary.json'); C=read(O/'correction_summary.json'); A=read(O/'search_ablation.json')
    old=read(ROOT/'results'/'summary.json'); v2=read(ROOT/'results'/'v2_summary.json'); h=read(ROOT/'results_holdout'/'v2_summary.json')
    lines=[]
    def p(s=''):lines.append(s)
    def table(headers,rows):
        parts=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
        for r in rows:parts.append('| '+' | '.join(map(str,r))+' |')
        p('\n'.join(parts))
    pct=lambda x:f'{100*x:.2f}%'
    f=lambda x:f'{x:.4f}'
    modes=['ROI center','Dark centroid','Projection','Gradient','Fast gradient']
    p('# ELG 5163 — Research support notes and reproducibility dossier')
    p('**Traditional Computer Vision for Eye-Contact Enhancement in Video Conferencing**')
    p('Working material for the team, not the final submitted research paper. Values are generated from actual result files. No LLM, neural network, external AI API, or generated face images are used by the experiment. Review and identify actual team contributions before submission.')
    p('## 1. Research question and narrative')
    p('The display and camera are at different positions, so a user who looks at the screen may not appear to make eye contact. We study a restricted monocular, frontal, small-vertical-offset case. We ask (RQ1) which classical eye-center method achieves the best accuracy/CPU-cost trade-off; (RQ2) whether a calibrated local displacement can reduce an estimated vertical mismatch; (RQ3) whether limiting the deformation protects surrounding features at the cost of correction amplitude. Our contribution is a practical comparative design, coarse-to-fine search and a bounded smooth warp in this specific pipeline, not a claim of inventing coarse-to-fine optimization or state-of-the-art gaze synthesis.')
    p('The professor explicitly prioritizes objective comparison and limitation analysis over eliminating all artifacts. Keep the story simple: locate, shift, limit distortion, compare. Show a success and a failure. Do not claim perfect eye contact.')
    p('## 2. Related work and scope')
    table(['Work','Main idea','Relationship to our implementation'],[
        ['Zhou & Geng (2004) [1]','Integral/variance and hybrid projection','Our darkness-weighted axis sums are a simplified projection baseline, not their complete hybrid method.'],
        ['Timm & Barth (2011) [2]','Radial gradient dot-product objective, darkness prior, postprocessing','Our positive-dot score and constrained search are inspired by this; different ROI detector, threshold, scoring and postprocessing.'],
        ['Criminisi et al. (2003) [3]','Stereo images and virtual-view synthesis','Different hardware and task; qualitative literature comparison only.'],
        ['Kuster et al. (2012) [4]','RGB-depth sensor and 3D gaze-corrected rendering','Our single RGB method avoids depth hardware, cannot reconstruct occluded regions.'],
        ['Smith et al. (2013) [5]','Gaze locking and controlled gaze dataset','We use their real images and target labels, not their gaze-locking classifier.']])
    p('## 3. Pipeline and methods')
    p('1. Convert RGB to grayscale; Haar boosted face and eye cascades locate two ROIs (Viola-Jones background [7]; pretrained OpenCV models). If detection fails, retain original image and count failure. Sort by image-left and image-right; no ground-truth coordinates used in the detector.')
    p('2. ROI center = geometric center. Dark centroid = weighted mean of pixels darker than the ROI 25th percentile with Hanning window. Projection = Gaussian smoothing, dark-pixel weights relative to 70th percentile, Hanning window, independent x/y sums and maxima.')
    p('3. Gradient score: resize ROI to width 40, preserve aspect ratio, smooth, compute Sobel gradients. Keep gradients above mean + 0.5 standard deviation (at least 1). For each candidate c, form unit vector d from c toward pixel i and unit gradient g. Score = mean(max(0,d·g)^2) × (0.15 + 0.85 × darkness(c)). Search central candidate window. Full gradient uses exhaustive candidates. Fast gradient uses the same score, float32 arithmetic, a stride-3 candidate grid, then dense search within ±3 pixels around the best coarse candidate. It can miss the global maximum. Search ablation separates numeric implementation and search-space effects.')
    p('4. Calibration: normalized vertical position t=(y_center−y_ROI)/h. Reference image has direct gaze. Requested shift d=(t_ref−t_current)h. The fixed baseline uses a constant 9% ROI-height shift (direction determined by the estimated offset in real-pair tests). V1 clips shift to ±18% height and uses a smooth radial field over ~34% ROI radius. Hard-mask variant uses an abrupt boundary. V2 keeps support within ≤23% ROI radius, smoothstep transition, displacement cap 0.32×vertical radius, and zero at the ROI borders. Remapping samples I(x,y−d·w(x,y)) with bilinear interpolation. V2 checks positive discrete vertical derivative to avoid foldover on tested maps. It does not guarantee natural appearance. Fast V2 changes current-frame localization only; reference is calibrated by full gradient for both methods.')
    p('## 4. Data and fair evaluation')
    p(f'BioID: {L["available"]} annotated grayscale images. Initial development sample {L["development_images"]} (seed 5163). New test set: remaining {L["test_images"]} images, image-disjoint but not proven subject-disjoint. Original two-eye coverage: {L["conditional_two_eye_images"]}/{L["test_images"]}. Every localizer receives identical original Haar eye boxes. Transformed images preserve labels; the detector is also rerun separately to measure coverage. Dark=0.55I, bright=clip(1.35I+15), noise=Gaussian sigma 12 gray levels (seed 731), blur=7×7 Gaussian sigma 1.5. Synthetic transformations are not new environmental captures. Timing is single-thread OpenCV wall-clock, warm-up, shuffled method order, localizer only; median, mean and p95 recorded. Python/NumPy overhead and hardware influence timings.')
    p('Columbia Gaze: 18 development subjects and 18 nonoverlapping validation subjects, three true images per subject at frontal head pose, 0° horizontal gaze and vertical −10/0/+10°. 33 accepted pairs + 3 rejected in each split; 66 accepted of 72 candidate pairs. Normalize detected faces to 384×384, attempt lower-face ECC translation alignment to reference. The original protocol retains alignment failures; a sensitivity analysis also uses aligned-only cases. The 18 validation subjects were held out during V2 design; V3 reuses them for a frozen-parameter follow-up, not a fresh untouched split. Public research photographs, not self-captured webcam frames.')
    p('Metrics: per-eye Euclidean error divided by manual interocular distance D. Standard worst-eye e=max(e_L,e_R)/D when e_L,e_R are raw pixel errors. Conditional success = number of two-eye detections with e≤threshold / number of two-eye detections; all-input success counts rejected images as failures. This avoids comparing a conditional per-eye rate to published face-level rates. Gaze correction: normalized vertical projection offset to reference, ROI pixel MAE, exterior change and a second template-correlation offset proxy. The latter chooses a reference patch via dark centroid, then finds the maximum normalized cross-correlation in a fixed neighborhood; match strength is recorded. It can match eyelids/glasses instead of iris, so neither proxy is ground truth. Do not infer angular or perceptual improvement.')
    p('## 5. Localization results — new image-disjoint BioID set')
    table(['Method','Mean per-eye error','Both eyes ≤.05 (conditional)','≤.10','≤.25','All inputs ≤.05','Median ms/eye','p95 ms/eye'],[[m,f(L['metrics']['original|'+m]['mean']),pct(L['metrics']['original|'+m]['emax_005']),pct(L['metrics']['original|'+m]['emax_010']),pct(L['metrics']['original|'+m]['emax_025']),pct(L['metrics']['original|'+m]['all_input_success_005']),f"{L['metrics']['original|'+m]['median_ms']:.3f}",f"{L['metrics']['original|'+m]['p95_ms']:.3f}"] for m in modes])
    g=L['metrics']['original|Gradient']; q=L['metrics']['original|Fast gradient']
    p(f"Fast vs exhaustive: median localizer speed ratio {g['median_ms']/q['median_ms']:.2f}×; conditional worst-eye success difference {(q['emax_005']-g['emax_005'])*100:+.2f} percentage points. Centers agree within 1 pixel in {pct(L['fast_agreement']['within_1_pixel'])} of accepted eyes. These are paired observations, not a proof of equivalence.")
    p('![Accuracy-speed trade-off](results_v3/speed_accuracy.png)')
    p('![Worst-eye cumulative error curve](results_v3/cdf.png)')
    p('### 5.1 Literature benchmark context (not head-to-head)')
    table(['Method/protocol','e≤.05','e≤.10','e≤.25'],[
        ['Timm & Barth published [2], Table 1','82.5%','93.4%','98.0%'],
        ['Zhou & Geng, as reported in [2], Table 1','not reported','not reported','94.8%'],
        *[[m+' (ours, conditional)',pct(L['metrics']['original|'+m]['emax_005']),pct(L['metrics']['original|'+m]['emax_010']),pct(L['metrics']['original|'+m]['emax_025'])] for m in ['Projection','Gradient','Fast gradient']]])
    p('Published work uses different eye-region extraction, full-dataset and postprocessing protocols. Do not rank these as a controlled reproduction or claim to beat the paper. Our controlled comparison is among implementations on identical ROIs; compare all-input success separately.')
    p('### 5.2 Robustness')
    table(['Condition','Detector coverage',*modes],[[c,pct(L['coverage'][c]),*[pct(L['metrics'][c+'|'+m]['emax_005']) for m in modes]] for c in ['original','dark','bright','noise','blur']])
    p('All method columns are conditional both-eye success at e≤.05 on the same original ROIs. Report detector coverage separately; this distinguishes localization sensitivity from detection failures.')
    p('![Robustness](results_v3/robustness.png)')
    p('### 5.3 Search ablation')
    table(['Variant','Timing samples','Median ms','Agreement within 1px vs original'],[[m,z['measurements'],f"{z['median_ms']:.3f}",pct(z['agreement_1px'])] for m,z in A.items()])
    p('This separate seeded sample of 120 test images (accepted ROIs only, 3 repeated trials) isolates the speed contribution from float32 arithmetic and the candidate-search reduction. Not all time improvement can be attributed to the coarse search.')
    p('### 5.4 Detector-only denoising (exploratory follow-up)')
    D=read(O/'detector_preprocess.json')
    table(['Input','Detector preprocessing','All images','Two-eye coverage','All-input strict success'],[[cond,m,D[cond+'|'+m]['n'],pct(D[cond+'|'+m]['coverage']),pct(D[cond+'|'+m]['all_input_success_005'])] for cond in ['original','noise'] for m in ['raw','Gaussian 3x3','Gaussian 5x5']])
    p('After observing the strong noise-related detector drop, rerun the same 1,221 test images with a newly seeded noise realization (8822, sigma 12 gray levels). Gaussian preprocessing is applied ONLY before Haar detection; fast gradient always receives the original condition image in the detected ROI. Compare raw, 3×3 sigma 0.8, and 5×5 sigma 1.2. Missing two-eye detections count as failures. This is exploratory and uses the same image split already inspected, not a fresh independent validation; do not replace the primary fixed-ROI results. The raw noise rate differs slightly from the first experiment because the noise seed differs.')
    p('## 6. Gaze correction experiments')
    p('### 6.1 Original controlled deformation')
    table(['Mode','Synthetic test cases','Mean ROI MAE'],[[m,z['n'],f(z['mean_mae'])] for m,z in old['synthetic'].items()])
    p('Artificial 4%, 9%, 14% downward shifts on real BioID images; compare against original. Fixed has lower mean pixel reconstruction error than V1 in this experiment. The synthetic test is not actual gaze and shares the original warp family; it is a controlled sanity check, not independent naturalness evidence.')
    p('![Synthetic reconstruction](results/synthetic_mae.png)')
    p('### 6.2 V1 and V2 real pairs')
    table(['Split','Mode','Vertical projection proxy','Reference ROI MAE','Exterior gray-level change'],[[s,m,f(z['proxy']),f(z['reference_mae']),f(z['exterior_change'])] for s,b in [('Development',v2),('Validation',h)] for m,z in b['modes'].items()])
    p('V2 exterior change is partly a direct consequence of compact support. It is a preservation metric, not an independent visual-quality score. Positive minimum vertical derivative across development/validation eyes: '+f(v2['min_jacobian'])+' / '+f(h['min_jacobian'])+'.')
    p('The participant image comparison is omitted from this public edition; reproduce it locally from the original dataset.')
    p('An inspected V1 failure example shows severe eyeglass-frame bending. V2 visibly reduces the frame distortion but may still stretch the iris or move too little. Show this failure rather than hiding it.')
    p('### 6.3 Follow-up: same correction with fast search and second proxy')
    for split in ['development','heldout']:
        p('#### '+split.title())
        table(['Mode','Pairs','Projection proxy','Template proxy','Template usable pairs','Mean NCC'],[[m,z['n'],f(z['projection']),f(z['template']) if z['template'] is not None else 'NA',z['template_n'],f(z['ncc']) if z['ncc'] is not None else 'NA'] for m,z in C['groups'][split+'|all'].items()])
    p('![Two proxy metrics](results_v3/correction_proxies.png)')
    p('The two estimates can disagree. NCC compares a small reference texture patch and may track reflections or eyelids; low correlation is not ignored after viewing results. Do not select a preferred metric merely because it favors our method.')
    table(['Split / method','Repeated frame measurements','Median ms','p95 ms'],[[m,z['n'],f"{z['median_ms']:.3f}",f"{z['p95_ms']:.3f}"] for m,z in C['timing'].items()])
    p('These times measure correction with known eye ROIs and full-gradient reference calibration already available; exclude face/eye detection, capture, registration and display. They are not measured webcam FPS.')
    p('### 6.4 Still-frame full pipeline timing')
    E=read(O/'end_to_end.json')
    table(['Mode','Input frames','Two-eye successes','Repeated measurements','Median total ms','p95 total ms','Median detector ms'],[[m,E['input_frames'],z['successful_frames'],z['measurements'],f"{z['median_total_ms']:.3f}",f"{z['p95_total_ms']:.3f}",f"{z['median_detection_ms']:.3f}"] for m,z in E['methods'].items()])
    p(f"Reference calibration failed for {len(E['reference_rejections'])} of the 18 held-out subjects; those subjects are excluded before timing. Raw photos resized to 640 px width with aspect ratio preserved. Five repeated trials per input, randomized order. Only successful input detections enter latency statistics, with frame counts reported. Includes grayscale conversion, Haar detection and warp, excludes image decoding, calibration, camera capture, display and I/O. Faster localization shifts the bottleneck to detection; do not multiply the reciprocal of this latency into a verified live FPS claim.")
    p('### 6.5 Failure analysis and sensitivity (exploratory)')
    for split in ['development','heldout']:
        table([split+' group','N pairs','Input projection','V1','V2','Fast V2'],[[group,z['none']['n'],*[f(z[m]['projection']) for m in ['none','adaptive','conservative','fast_conservative']]] for group in ['all','aligned_only','glasses','no_glasses','minus10','plus10'] if (z:=C['groups'][split+'|'+group])])
    p('Glasses labels: visually classified from the reference contact sheet by the assistant, not independently verified dataset labels. Subject 0008 has a clear failed reference crop/registration. All-pair results remain primary; aligned-only sensitivity is shown transparently. Small groups, repeated subjects and confounding mean subgroup differences are descriptive, not causal. Do not report statistical significance from treating eyes/pairs as independent subjects.')
    p('## 7. Discussion and limits')
    p('The study illustrates two trade-offs. First, full gradient search may be more accurate than darkness projections but requires many candidate-pixel comparisons; coarse-to-fine tries to reduce this cost. Second, changing more surrounding pixels can improve an estimated offset while visibly warping eyeglasses or eyelids; V2 limits that damage. The synthetic MAE, real-pair projection proxy, template proxy and visual observations measure different properties. Do not force a single winner. The prior V1 subject-bootstrap interval includes zero on the development set. Independent labels of corrected iris centers, genuine webcam pairs, participant ratings of naturalness, subject-disjoint BioID evaluation and temporal stability remain unverified. The Columbia eye-corner file is mostly automatically generated by a third-party detector, so it is not used as manual iris truth.')
    p('## 8. Recommended paper structure (write in your own words)')
    p('Abstract: problem, classical approach, datasets, measured result and limitation. Introduction: camera/display disparity and restricted scope. Related work: [1]–[5], separate localization from view synthesis. Methods: fixed inputs, ROI detector, score, coarse search, warp and reference calibration. Experimental design: datasets, splits, metrics/denominators, transformations, timing. Results: accuracy/speed, robustness, correction/visual comparison, independent V2 validation. Discussion: why methods disagree, why artifacts happen, limitation of proxies, detection failures. Conclusion: qualified findings and next steps. Identify personal contributions from actual work and revisions; no fabricated authorship.')
    p('## 9. Presentation and defense')
    p('Explain the same gradient score twice: exhaustive grid vs stride-3 grid + local refinement. Use one speed/accuracy chart and one visual failure comparison. Explain that emax means both eyes must be accurate. On correction, emphasize V1/V2 trade-off, not claimed gaze angle. If asked why not deep learning, explain the traditional vision research scope. If asked whether it works live, demonstrate only after actual consent-based camera calibration; offline processing tests are not live benchmarks.')
    p('## 10. Reproducibility and files')
    p(f'Python {sys.version.split()[0]}; OpenCV {cv.__version__}; NumPy {np.__version__}; OS {platform.platform()}. Run from the project directory. Original pipeline: run_all.bat. Extended experiments: localization_v3_experiment.py, search_ablation.py, correction_v3_experiment.py, end_to_end_benchmark.py and detector_preprocess.py; run sequentially for timing. Generate updated documentation with make_research_notes.py and the concise main slides with make_presentation_v3.py. Results in results/, results_holdout/, results_v3/. Raw CSV/JSON retained. Manual annotation tool prepares tasks but no manual iris scores exist yet. See README.md and presentation guide.')
    p('## 11. References and provenance')
    p('[1] Z.-H. Zhou and X. Geng, "Projection functions for eye detection," Pattern Recognition, vol. 37, no. 5, pp. 1049-1056, 2004. DOI: https://doi.org/10.1016/j.patcog.2003.09.006 ; publisher: https://www.sciencedirect.com/science/article/abs/pii/S0031320303003674 ; author manuscript: https://www.lamda.nju.edu.cn/publication/pr04.pdf')
    p('[2] F. Timm and E. Barth, "Accurate Eye Centre Localisation by Means of Gradients," Proc. VISAPP, pp. 125-130, 2011. DOI: https://doi.org/10.5220/0003326101250130 ; original PDF: https://www.inb.uni-luebeck.de/fileadmin/files/PUBPDFS/TiBa11b.pdf (Eq. 4 and Table 1).')
    p('[3] A. Criminisi, J. Shotton, A. Blake, and P. H. S. Torr, "Gaze Manipulation for One-to-one Teleconferencing," Proc. IEEE ICCV, pp. 191-198, 2003. DOI: https://doi.org/10.1109/ICCV.2003.1238340 ; authors institution: https://www.microsoft.com/en-us/research/publication/gaze-manipulation-for-one-to-one-teleconferencing/')
    p('[4] C. Kuster, T. Popa, J.-C. Bazin, C. Gotsman, and M. Gross, "Gaze Correction for Home Video Conferencing," ACM Transactions on Graphics, vol. 31, no. 6, Art. 174, pp. 174:1-174:6, 2012. DOI: https://doi.org/10.1145/2366145.2366193 ; ETH Zurich: https://cgl.ethz.ch/publications/papers/paperKus12.php')
    p('[5] B. A. Smith, Q. Yin, S. K. Feiner, and S. K. Nayar, "Gaze Locking: Passive Eye Contact Detection for Human-Object Interaction," Proc. ACM UIST, pp. 271-280, 2013. DOI: https://doi.org/10.1145/2501988.2501994 ; official dataset: https://www.cs.columbia.edu/CAVE/databases/columbia_gaze/ (non-commercial research use).')
    p('[6] BioID, "BioID Face Database," official dataset description and manual eye-position annotations: https://www.bioid.com/face-database/ ; research archive: https://ftp.fau.de/pub/facedb/ . Follow the dataset terms.')
    p('[7] P. Viola and M. J. Jones, "Robust Real-Time Face Detection," International Journal of Computer Vision, vol. 57, no. 2, pp. 137-154, 2004. DOI: https://doi.org/10.1023/B:VISI.0000013087.49260.fb . Background for the boosted cascade; our implementation uses pretrained OpenCV cascades.')
    p("See [REFERENCES_VERIFIED.md](REFERENCES_VERIFIED.md) for the verification trail and claim boundaries.")
    (ROOT/'RESEARCH_SUPPORT.md').write_text('\n\n'.join(lines),encoding='utf-8')
    print('Saved RESEARCH_SUPPORT.md')
if __name__=='__main__':main()
