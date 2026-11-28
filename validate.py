from pathlib import Path
import csv,json
import numpy as np
import cv2 as cv
from vision import projection,gradient,warp_eye,correct,eye_boxes
R=Path(__file__).resolve().parent; O=R/'results'
# Unit tests for coordinate direction, identity and bounds.
yy,xx=np.mgrid[:64,:64]; img=np.full((64,64),220,np.uint8); img[(xx-32)**2+(yy-32)**2<=8**2]=20
for method in (projection,gradient):
    c=method(img); assert np.linalg.norm(c-[32,32])<3,(method.__name__,c)
box=(0,0,64,64)
assert np.array_equal(warp_eye(img,box,[32,32],0),img)
up=warp_eye(img,box,[32,32],-5); down=warp_eye(img,box,[32,32],5)
assert gradient(up)[1]<gradient(img)[1]<gradient(down)[1]
assert np.array_equal(up[0],img[0]) and np.array_equal(up[-1],img[-1])
# Check experimental outputs and pair-wise comparisons.
def rows(name):
    with (O/name).open(newline='') as f: return list(csv.DictReader(f))
loc=rows('localization.csv'); det=rows('detection.csv'); synth=rows('synthetic_correction.csv'); pair=rows('paired_gaze.csv')
assert len(loc)==231*2*2*3 and len(det)==300*3 and len(synth)==231*3*4 and len(pair)==33*4
by={}
for r in pair: by.setdefault((r['subject'],r['angle']),{})[r['mode']]=float(r['proxy_vertical_error'])
assert all(set(v)=={'none','fixed','adaptive','hard'} for v in by.values())
d=np.array([v['none']-v['adaptive'] for v in by.values()])
delta_by={}
for (s,a),v in by.items(): delta_by.setdefault(s,[]).append(v['none']-v['adaptive'])
subject_delta=np.array([np.mean(v) for v in delta_by.values()])
rng=np.random.default_rng(5163); bs=np.mean(rng.choice(subject_delta,(10000,len(subject_delta)),replace=True),axis=1)
result={'tests':'PASS','improved_pairs':int(np.sum(d>1e-9)),'unchanged_pairs':int(np.sum(np.abs(d)<=1e-9)),'worse_pairs':int(np.sum(d< -1e-9)),'subject_mean_improvement':float(subject_delta.mean()),'subject_bootstrap_95pct_interval':list(map(float,np.quantile(bs,[.025,.975]))),'loc_rows':len(loc),'pair_rows':len(pair),'synth_rows':len(synth),'warning':'Bootstrap descriptive interval on proxy, not true gaze error; subjects selected systematically, not random population sample.'}
(O/'validation.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
