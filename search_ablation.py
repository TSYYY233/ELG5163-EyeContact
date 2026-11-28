"""Isolate coarse-to-fine search from the float32 implementation change."""
from pathlib import Path
import csv,json,time
import cv2 as cv
import numpy as np
from vision import eye_boxes,gradient
from localizers_v3 import fast_gradient
ROOT=Path(__file__).resolve().parent; O=ROOT/'results_v3';cv.setNumThreads(1)
def main():
    files=sorted((ROOT/'data'/'bioid').rglob('*.pgm'))
    dev=set(np.random.default_rng(5163).choice(len(files),300,replace=False).tolist())
    test=[p for i,p in enumerate(files) if i not in dev]
    chosen=np.random.default_rng(449).choice(len(test),120,replace=False)
    methods={'Original exhaustive':gradient,'Float32 exhaustive':lambda r:fast_gradient(r,step=1),'Float32 coarse-to-fine':fast_gradient}
    rng=np.random.default_rng(449);rows=[]
    for f in methods.values():f(np.ones((40,40),np.uint8)*100)
    for i in chosen:
        p=test[i];g=cv.imread(str(p),0);boxes=eye_boxes(g)
        if len(boxes)!=2:continue
        for j,(x,y,w,h) in enumerate(boxes):
            roi=g[y:y+h,x:x+w]; points={}
            for trial in range(3):
                names=list(methods);rng.shuffle(names)
                for m in names:
                    t=time.perf_counter();c=methods[m](roi);ms=(time.perf_counter()-t)*1000
                    rows.append(dict(image=p.stem,eye=j,trial=trial,method=m,ms=ms,x=c[0],y=c[1]))
    with (O/'search_ablation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={}
    base={(r['image'],r['eye'],r['trial']):(r['x'],r['y']) for r in rows if r['method']=='Original exhaustive'}
    for m in methods:
        a=[r for r in rows if r['method']==m]
        err=[np.linalg.norm(np.array([r['x'],r['y']])-base[(r['image'],r['eye'],r['trial'])]) for r in a]
        result[m]={'measurements':len(a),'median_ms':float(np.median([r['ms'] for r in a])),'agreement_1px':float(np.mean(np.array(err)<=1)),'mean_difference_px':float(np.mean(err))}
    (O/'search_ablation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
