"""Still-frame end-to-end timing on held-out Columbia images.
Includes grayscale conversion, Haar detection and correction; excludes disk/camera/display.
"""
from pathlib import Path
import csv,json,time
import cv2 as cv
import numpy as np
from vision import eye_boxes,localize
from webcam_demo import apply
ROOT=Path(__file__).resolve().parent; O=ROOT/'results_v3'
cv.setNumThreads(1)
def load(p):
    im=cv.imread(str(p))
    return cv.resize(im,(640,round(im.shape[0]*640/im.shape[1])),interpolation=cv.INTER_AREA)
def main():
    data=ROOT/'data'/'columbia_holdout'; rows=[]; rej=[]
    for p in sorted(data.glob('*_0P_0V_0H.jpg')):
        sid=p.name.split('_')[0]; ref=load(p); g=cv.cvtColor(ref,cv.COLOR_BGR2GRAY); b=eye_boxes(g)
        if len(b)!=2:
            rej.append([sid,'reference','two-eye failure']);continue
        targets=[(localize(g,z)[1]-z[1])/z[3] for z in b]
        for angle in [-10,10]:
            src=load(data/f'{sid}_2m_0P_{angle}V_0H.jpg')
            rng=np.random.default_rng(100+int(sid)+angle)
            for trial in range(5):
                modes=['conservative','fast_conservative'];rng.shuffle(modes)
                for m in modes:
                    t=time.perf_counter(); gray=cv.cvtColor(src,cv.COLOR_BGR2GRAY); bb=eye_boxes(gray); mid=time.perf_counter()
                    out,_=apply(src,bb,targets,m); end=time.perf_counter()
                    rows.append(dict(subject=sid,angle=angle,trial=trial,mode=m,success=len(bb)==2,detect_ms=(mid-t)*1000,total_ms=(end-t)*1000))
    with (O/'end_to_end.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={'reference_rejections':rej,'input_frames':len({(r['subject'],r['angle']) for r in rows}),'methods':{}}
    for m in ['conservative','fast_conservative']:
        all_rows=[r for r in rows if r['mode']==m];a=[r for r in all_rows if r['success']]
        result['methods'][m]={'successful_frames':len({(r['subject'],r['angle']) for r in a}),'measurements':len(a),'median_total_ms':float(np.median([r['total_ms'] for r in a])),'p95_total_ms':float(np.percentile([r['total_ms'] for r in a],95)),'median_detection_ms':float(np.median([r['detect_ms'] for r in a]))}
    (O/'end_to_end.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
