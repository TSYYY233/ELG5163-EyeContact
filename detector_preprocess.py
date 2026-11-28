"""Detector-only Gaussian preprocessing: exploratory response to noise failures."""
from pathlib import Path
import csv,json
import cv2 as cv
import numpy as np
from vision import eye_boxes
from localizers_v3 import fast_gradient
from experiment import label
ROOT=Path(__file__).resolve().parent; O=ROOT/'results_v3'
cv.setNumThreads(1)
def main():
    files=sorted((ROOT/'data'/'bioid').rglob('*.pgm'))
    labs={p.stem:p for p in (ROOT/'data').rglob('*.eye')}
    files=[p for p in files if p.stem in labs]
    dev=set(np.random.default_rng(5163).choice(len(files),300,replace=False).tolist())
    files=[p for i,p in enumerate(files) if i not in dev]
    rng=np.random.default_rng(8822); rows=[]
    for i,p in enumerate(files):
        g=cv.imread(str(p),0); gt=label(labs[p.stem]); gt=gt[np.argsort(gt[:,0])]; iod=np.linalg.norm(gt[0]-gt[1])
        for cond,im in [('original',g),('noise',np.uint8(np.clip(g.astype(float)+rng.normal(0,12,g.shape),0,255)))]:
            for method,det in [('raw',im),('Gaussian 3x3',cv.GaussianBlur(im,(3,3),.8)),('Gaussian 5x5',cv.GaussianBlur(im,(5,5),1.2))]:
                boxes=eye_boxes(det); e=None
                if len(boxes)==2:
                    err=[]
                    for j,(x,y,w,h) in enumerate(boxes):
                        # Localizer always sees original condition image, not detector smoothing.
                        c=fast_gradient(im[y:y+h,x:x+w])+[x,y]
                        err.append(np.linalg.norm(c-gt[j])/iod)
                    e=float(max(err))
                rows.append(dict(image=p.stem,condition=cond,detector_preprocess=method,two_eyes=len(boxes)==2,emax='' if e is None else e,success_005=e is not None and e<=.05))
        if (i+1)%300==0:print(i+1,'/',len(files),flush=True)
    with (O/'detector_preprocess.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={}
    for c in ['original','noise']:
        for m in ['raw','Gaussian 3x3','Gaussian 5x5']:
            a=[r for r in rows if r['condition']==c and r['detector_preprocess']==m]
            result[c+'|'+m]={'n':len(a),'coverage':float(np.mean([r['two_eyes'] for r in a])),'all_input_success_005':float(np.mean([r['success_005'] for r in a]))}
    (O/'detector_preprocess.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
