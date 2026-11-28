"""Reproduce the V3 comparison on eight additional Columbia subjects.

The selection and settings match the recorded experiment. This is reproduction,
not a fresh validation set for further parameter tuning. Images remain local.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import re

import cv2 as cv
import numpy as np
from remotezip import RemoteZip
from paired_experiment import face_crop, register, boxes_from_face
from vision import localize
from v3_experiment import run, save_csv

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'/'columbia_lid_v3'
PREPARED = ROOT/'results_lid_v3'/'new_subject_prepared'
OUT = ROOT/'results_lid_v3'/'new_subjects'
URL = 'https://ceal.cs.columbia.edu/static/materials/columbiagaze/columbia_gaze_data_set.zip'


def valid_eye_geometry(boxes, shape):
    if len(boxes) != 2:
        return False
    (x1, y1, w1, h1), (x2, y2, w2, h2) = boxes
    separation = (x2+w2/2)-(x1+w1/2)
    return (.18*shape[1] <= separation <= .75*shape[1]
            and abs((y2+h2/2)-(y1+h1/2)) <= .16*shape[0]
            and max(h1, h2)/min(h1, h2) <= 1.8)


def main():
    cv.setNumThreads(1)
    with RemoteZip(URL) as archive:
        eligible = [n for n in archive.namelist()
                    if re.search(r'/\d+_2m_0P_(?:-10|0|10)V_0H\.jpg$', n)]
    all_ids = sorted({Path(n).name.split('_')[0] for n in eligible})
    development = set(all_ids[::3][:18])
    old_holdout = set([s for s in all_ids if s not in development][::2][:18])
    subjects = [s for s in all_ids if s not in development | old_holdout][:8]
    names = [n for n in eligible if Path(n).name.split('_')[0] in subjects]
    assert len(subjects) == 8 and len(names) == 24
    DATA.mkdir(parents=True, exist_ok=True)
    def download(group):
        with RemoteZip(URL) as archive:
            for name in group:
                path = DATA/Path(name).name
                if not path.exists():
                    path.write_bytes(archive.read(name))
                if cv.imread(str(path)) is None:
                    raise RuntimeError(f'Unreadable image: {path}')
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, [names[i::4] for i in range(4)]))

    accepted, rejected = [], []
    for sid in subjects:
        ref = face_crop(DATA/f'{sid}_2m_0P_0V_0H.jpg')
        for angle in [-10, 10]:
            case = f'{sid}_{angle:+d}'
            src = face_crop(DATA/f'{sid}_2m_0P_{angle}V_0H.jpg')
            reason = None
            if ref is None or src is None:
                reason = 'face_detection'
            elif not valid_eye_geometry(boxes_from_face(ref), ref.shape):
                reason = 'reference_two_eye_geometry'
            elif not valid_eye_geometry(boxes_from_face(src), src.shape):
                reason = 'source_two_eye_geometry'
            if reason is None:
                target, aligned = register(src, ref)
                if not aligned:
                    reason = 'reference_registration'
            if reason is None:
                boxes = boxes_from_face(src)
                gray = cv.cvtColor(target, cv.COLOR_BGR2GRAY)
                for x, y, w, h in boxes:
                    c = (localize(gray, (x, y, w, h))-[x, y])/[w, h]
                    if np.any(c < .15) or np.any(c > .85):
                        reason = 'reference_center_outside_common_roi'
            if reason:
                rejected.append(dict(case=case, subject=sid, angle=angle, reason=reason))
                print('Rejected:', case, reason, flush=True)
                continue
            folder = PREPARED/'pairs'/case
            folder.mkdir(parents=True, exist_ok=True)
            cv.imwrite(str(folder/'input.png'), src)
            cv.imwrite(str(folder/'reference.png'), target)
            (folder/'boxes.json').write_text(json.dumps(boxes))
            accepted.append(dict(subject=sid, angle=angle, aligned=True))
    PREPARED.mkdir(parents=True, exist_ok=True)
    save_csv(PREPARED/'paired_gaze.csv', accepted)
    save_csv(PREPARED/'rejections.csv', rejected)
    (PREPARED/'protocol.json').write_text(json.dumps({
        'subjects': subjects, 'candidate_pairs': 16, 'accepted_pairs': len(accepted),
        'rejected_pairs': rejected, 'selection': 'First eight sorted subjects outside both original splits.',
        'note': 'All preprocessing decisions precede method outputs; retain V3 no-ops.'}, indent=2))
    if not accepted:
        raise RuntimeError('No valid pairs; inspect preprocessing rejections.')
    # A previous run may leave old folders behind. Only this run's accepted
    # cases enter the denominator; never delete or silently reuse stale cases.
    run(PREPARED, OUT, case_names={f"{r['subject']}_{r['angle']:+d}" for r in accepted})


if __name__ == '__main__':
    main()
