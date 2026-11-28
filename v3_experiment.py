"""Compare V1, V2 and the eyelid-constrained V3 on identical prepared pairs.

All scores here are automatic proxies. They are not human labels or gaze angles.
Images are retained for every accepted preprocessing pair, including V3 no-ops.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter

HERE = Path(__file__).resolve().parent
BASE = HERE
sys.path.insert(0, str(BASE))
import cv2 as cv
import numpy as np
from vision import localize, correct
from vision_v2 import correct_conservative, displacement
from vision_v3 import correct_lid_constrained, constrained_field, Settings, settings_dict


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def crop_bounds(boxes, shape):
    x = max(0, min(b[0] for b in boxes) - 4)
    y = max(0, min(b[1] for b in boxes) - 4)
    right = min(shape[1], max(b[0]+b[2] for b in boxes) + 4)
    bottom = min(shape[0], max(b[1]+b[3] for b in boxes) + 4)
    return x, y, right, bottom


def panel(case, frames, boxes):
    x, y, right, bottom = crop_bounds(boxes, frames[0][1].shape)
    width = 320
    height = round((bottom-y)*width/(right-x))
    tiles = []
    for name, image in frames:
        # A common crop and one uniform scale preserve eye geometry.
        tile = cv.resize(image[y:bottom, x:right], (width, height), interpolation=cv.INTER_NEAREST)
        tile = cv.copyMakeBorder(tile, 29, 0, 0, 0, cv.BORDER_CONSTANT, value=(32, 32, 32))
        cv.putText(tile, name, (8, 20), cv.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1, cv.LINE_AA)
        tiles.append(tile)
    sheet = np.hstack(tiles)
    sheet = cv.copyMakeBorder(sheet, 27, 0, 0, 0, cv.BORDER_CONSTANT, value=(245, 245, 245))
    cv.putText(sheet, case, (8, 19), cv.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv.LINE_AA)
    return sheet


def contour_overlay(image, boxes, geometry, diagnostics):
    overlay = image.copy()
    for box, contour, info in zip(boxes, geometry, diagnostics):
        x, y, w, h = box
        color = (0, 210, 0) if info['accepted'] else (0, 150, 255)
        cv.rectangle(overlay, (x, y), (x+w-1, y+h-1), color, 1)
        if contour is None:
            continue
        cx, cy = contour['center']
        xs = np.arange(contour['x_range'][0], contour['x_range'][1]+1)
        u = (xs-cx)/contour['radius']
        for key in ['upper', 'lower']:
            ys = np.polyval(contour[key], u)
            points = np.column_stack([xs+x, ys+y]).round().astype(np.int32)
            cv.polylines(overlay, [points], False, (0, 0, 255), 1, cv.LINE_AA)
        cv.circle(overlay, (round(cx+x), round(cy+y)), 2, (255, 0, 0), -1)
    return overlay


def original_v1_field(box, center, requested):
    x, y, w, h = box
    cx, cy = center
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    radius = np.hypot((xx-cx)/max(3., .34*w), (yy-cy)/max(3., .34*h))
    t = np.clip(1-radius, 0, 1)
    return yy, np.clip(requested, -.18*h, .18*h)*t*t*(3-2*t)


def run(source, output, case_names=None):
    cv.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    rows, eye_rows, sheets, overlays = [], [], [], []
    settings = Settings()
    if not (source/'pairs').is_dir():
        raise SystemExit('Prepared pairs not found. Run paired_experiment.py first or pass --source PATH.')
    aligned = {}
    score_file = source/'paired_gaze.csv'
    if score_file.exists():
        with score_file.open(newline='') as f:
            for row in csv.DictReader(f):
                aligned[f"{row['subject']}_{int(row['angle']):+d}"] = row['aligned'] == 'True'
    for folder in sorted((source/'pairs').iterdir()):
        if not folder.is_dir():
            continue
        if case_names is not None and folder.name not in case_names:
            continue
        src = cv.imread(str(folder/'input.png'))
        ref = cv.imread(str(folder/'reference.png'))
        boxes = json.loads((folder/'boxes.json').read_text())
        assert src is not None and ref is not None and src.shape == ref.shape
        assert len(boxes) == 2
        g, r = gray(src), gray(ref)
        targets = [(localize(r, b)[1]-b[1])/b[3] for b in boxes]
        truth_proxy = [localize(r, b, 'projection')[1] for b in boxes]
        v1, _ = correct(src, boxes, targets, 'adaptive')
        v2, _, _ = correct_conservative(src, boxes, targets)
        start = time.perf_counter()
        v3, diag, geometry = correct_lid_constrained(src, boxes, targets, settings)
        v3_ms = 1000*(time.perf_counter()-start)
        # Verify the original methods reproduce the previously stored outputs.
        for name, actual in [('adaptive', v1), ('conservative', v2)]:
            previous = folder/(name+'.png')
            if previous.exists():
                assert np.array_equal(actual, cv.imread(str(previous))), (folder.name, name)
        dest = output/'pairs'/folder.name
        dest.mkdir(parents=True, exist_ok=True)
        for name, image in [('reference', ref), ('input', src), ('v1', v1), ('v2', v2), ('v3', v3)]:
            assert cv.imwrite(str(dest/(name+'.png')), image)
        (dest/'boxes.json').write_text(json.dumps(boxes))
        frames = [('Reference', ref), ('Input', src), ('V1 original', v1), ('V2 original', v2), ('V3 eyelid constrained', v3)]
        sheet = panel(folder.name, frames, boxes)
        cv.imwrite(str(dest/'comparison.png'), sheet)
        sheets.append(sheet)
        overlay = contour_overlay(src, boxes, geometry, diag)
        cv.imwrite(str(dest/'estimated_contours.png'), overlay)
        overlays.append(panel(folder.name, [('Input', src), ('Estimated contours (unverified)', overlay), ('V3 eyelid constrained', v3)], boxes))
        for mode, image in [('input', src), ('v1', v1), ('v2', v2), ('v3', v3)]:
            a = gray(image)
            error = np.mean([abs(localize(a, b, 'projection')[1]-z)/b[3] for b, z in zip(boxes, truth_proxy)])
            mae = np.mean([np.abs(a[y:y+h, x:x+w].astype(float)-r[y:y+h, x:x+w]).mean() for x, y, w, h in boxes])
            changed = np.mean([np.mean(np.any(image[y:y+h, x:x+w] != src[y:y+h, x:x+w], axis=2)) for x, y, w, h in boxes])
            rows.append(dict(case=folder.name, mode=mode, aligned=aligned.get(folder.name),
                             projection_proxy=float(error), reference_roi_mae=float(mae),
                             changed_pixel_fraction=float(changed)))
        affected_union = np.zeros(src.shape[:2], bool)
        for eye, (box, target, info) in enumerate(zip(boxes, targets, diag)):
            x, y, w, h = box
            center = localize(g, box)-[x, y]
            requested = target*h-center[1]
            xx, yy, field, checked, _ = constrained_field(g[y:y+h, x:x+w], center, requested, settings)
            assert info == checked
            assert np.all(field[[0, -1]] == 0) and np.all(field[:, [0, -1]] == 0)
            affected_union[y:y+h, x:x+w] |= field != 0
            yy1, field1 = original_v1_field(box, center, requested)
            _, yy2, field2, _ = displacement(box, center+[x, y], requested)
            for mode, ys, f in [('v1', yy1, field1), ('v2', yy2, field2), ('v3', yy, field)]:
                jac = np.diff(ys-f, axis=0)
                eye_rows.append(dict(case=folder.name, eye=eye, mode=mode, requested=float(requested),
                    accepted=info['accepted'] if mode == 'v3' else '', reason=info['reason'] if mode == 'v3' else '',
                    amplitude=info.get('amplitude', 0) if mode == 'v3' else '',
                    max_abs_field=float(np.max(np.abs(f))), min_vertical_jacobian=float(jac.min()),
                    max_vertical_jacobian=float(jac.max()),
                    contour_quality=json.dumps(info.get('contour_quality')) if mode == 'v3' else '',
                    v3_time_ms=v3_ms if mode == 'v3' else ''))
        assert np.array_equal(v3[~affected_union], src[~affected_union])
        print(folder.name, 'V3 corrected eyes', sum(d['accepted'] for d in diag),
              'reasons', [d['reason'] for d in diag], flush=True)
    if not rows:
        raise SystemExit('No prepared pairs found in the source folder.')
    save_csv(output/'comparison.csv', rows)
    save_csv(output/'eye_diagnostics.csv', eye_rows)
    summary = {'cases': len(sheets), 'settings': settings_dict(settings), 'modes': {},
               'metric_warning': 'Automatic projection and pixel differences are not human gaze/naturalness scores.',
               'contour_warning': 'Estimated contours are heuristic and may follow iris/glasses instead of eyelids.',
               'implementation': 'Eyelid-constrained V3; original V1/V2 retained for comparison.'}
    for mode in ['input', 'v1', 'v2', 'v3']:
        subset = [r for r in rows if r['mode'] == mode]
        summary['modes'][mode] = {key: float(np.mean([r[key] for r in subset]))
            for key in ['projection_proxy', 'reference_roi_mae', 'changed_pixel_fraction']}
        if mode != 'input':
            e = [r for r in eye_rows if r['mode'] == mode]
            summary['modes'][mode].update(min_vertical_jacobian=min(r['min_vertical_jacobian'] for r in e),
                max_vertical_jacobian=max(r['max_vertical_jacobian'] for r in e))
    v3_rows = [r for r in eye_rows if r['mode'] == 'v3']
    summary['v3_eye_decisions'] = dict(Counter(r['reason'] for r in v3_rows))
    summary['v3_corrected_eyes'] = sum(r['accepted'] for r in v3_rows)
    summary['eye_count'] = len(v3_rows)
    for name in ['vision_v3.py', 'v3_experiment.py']:
        summary[name+'_sha256'] = hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    (output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    for start in range(0, len(sheets), 5):
        cv.imwrite(str(output/f'comparisons_{start//5+1:02d}.png'), np.vstack(sheets[start:start+5]))
        cv.imwrite(str(output/f'contours_{start//5+1:02d}.png'), np.vstack(overlays[start:start+5]))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=BASE/'results')
    parser.add_argument('--out', type=Path, default=HERE/'results_lid_v3')
    args = parser.parse_args()
    run(args.source, args.out)
