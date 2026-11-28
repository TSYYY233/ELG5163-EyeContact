from pathlib import Path
import csv,json,time
import cv2 as cv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vision import FACE,eye_boxes,localize,correct
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'/'columbia'; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
def face_crop(path):
    im=cv.imread(str(path))
    if im is None: return None
    im=cv.resize(im,(960,round(im.shape[0]*960/im.shape[1])))
    gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    faces=FACE.detectMultiScale(gray,1.1,4,minSize=(90,90))
    if not len(faces): return None
    x,y,w,h=map(int,max(faces,key=lambda r:r[2]*r[3]))
    return cv.resize(im[y:y+h,x:x+w],(384,384))
def register(src,ref):
    # Reference aligned to source using non-eye pixels (lower face).
    a=cv.cvtColor(src,cv.COLOR_BGR2GRAY); b=cv.cvtColor(ref,cv.COLOR_BGR2GRAY)
    mask=np.zeros_like(a); mask[200:355,45:340]=255
    W=np.eye(2,3,dtype=np.float32)
    try:
        _,W=cv.findTransformECC(a,b,W,cv.MOTION_TRANSLATION,(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,80,1e-5),mask,5)
        if abs(W[0,2])>30 or abs(W[1,2])>30: return ref,False
        return cv.warpAffine(ref,W,(384,384),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REFLECT_101),True
    except cv.error: return ref,False
def boxes_from_face(im):
    # Haar eye detection directly within face crop (avoid re-detecting a tightly cropped face).
    from vision import EYE
    g=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    y0=46
    found=EYE.detectMultiScale(g[y0:250],1.1,3,minSize=(42,42))
    boxes=[]
    for side in (0,1):
        candidates=[r for r in found if (r[0]+r[2]/2>=192)==bool(side)]
        if candidates:
            x,y,w,h=map(int,max(candidates,key=lambda r:r[2]*r[3]))
            boxes.append((x,y+y0,w,h))
    return boxes
def main():
    refs=sorted(DATA.glob('*_0P_0V_0H.jpg'))
    rows=[]; rejected=[]; panels=[]; scores=[]
    for p in refs:
        sid=p.name.split('_')[0]; ref=face_crop(p)
        for angle in (-10,10):
            q=DATA/f'{sid}_2m_0P_{angle}V_0H.jpg'
            if not q.exists(): continue
            t=time.perf_counter(); src=face_crop(q)
            if src is None or ref is None:
                rejected.append([sid,angle,'face detection']); continue
            target,aligned=register(src,ref)
            boxes=boxes_from_face(src)
            if len(boxes)!=2:
                rejected.append([sid,angle,'eye detection']); continue
            g=cv.cvtColor(src,cv.COLOR_BGR2GRAY); r=cv.cvtColor(target,cv.COLOR_BGR2GRAY)
            targets=[(localize(r,b,'gradient')[1]-b[1])/b[3] for b in boxes]
            truth_proxy=[localize(r,b,'projection')[1] for b in boxes]
            # -10 and +10 are both included; fixed baseline uses gaze direction
            # determined by the sign of the estimated reference offset, not ground truth.
            preprocess_ms=(time.perf_counter()-t)*1000
            from vision import warp_eye
            fixed=src.copy(); start=time.perf_counter()
            for b,tar in zip(boxes,targets):
                c=localize(g,b); y=b[1]; h=b[3]
                sign=np.sign(tar-(c[1]-y)/h)
                fixed=warp_eye(fixed,b,c,sign*.09*h)
            fixed_ms=(time.perf_counter()-start)*1000
            adaptive,ad_ms=correct(src,boxes,targets,'adaptive')
            hard,hard_ms=correct(src,boxes,targets,'hard')
            frames={'none':(src,0.),'fixed':(fixed,fixed_ms),'adaptive':(adaptive,ad_ms),'hard':(hard,hard_ms)}
            for mode,(frame,ms) in frames.items():
                gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
                err=np.mean([abs(localize(gray,b,'projection')[1]-z)/b[3] for b,z in zip(boxes,truth_proxy)])
                mae=np.mean([np.mean(np.abs(gray[y:y+h,x:x+w].astype(float)-r[y:y+h,x:x+w].astype(float))) for x,y,w,h in boxes])
                rows.append(dict(subject=sid,angle=angle,mode=mode,proxy_vertical_error=err,roi_mae=mae,correction_ms=ms,preprocess_ms=preprocess_ms,aligned=aligned))
            # Store all outputs (not cherry-picked).
            folder=OUT/'pairs'/f'{sid}_{angle:+d}'; folder.mkdir(parents=True,exist_ok=True)
            for name,im in [('reference',target),('input',src),('fixed',fixed),('adaptive',adaptive),('hard',hard)]:
                cv.imwrite(str(folder/(name+'.png')),im)
            (folder/'boxes.json').write_text(json.dumps(boxes))
            # Enlarged common eye region for a readable contact sheet.
            x=min(b[0] for b in boxes); y=min(b[1] for b in boxes)
            X=max(b[0]+b[2] for b in boxes); Y=max(b[1]+b[3] for b in boxes)
            tiles=[]
            for name,im in [('Reference',target),('Input',src),('Fixed',fixed),('Adaptive',adaptive),('Hard',hard)]:
                tile=cv.resize(im[y:Y,x:X],(220,90))
                tile=cv.copyMakeBorder(tile,24,0,0,0,cv.BORDER_CONSTANT,value=(30,30,30))
                cv.putText(tile,name,(5,17),cv.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv.LINE_AA)
                tiles.append(tile)
            panel=np.hstack(tiles); cv.imwrite(str(folder/'comparison.png'),panel)
            panels.append(panel)
            e={r['mode']:r['proxy_vertical_error'] for r in rows[-4:]}
            scores.append((e['none']-e['adaptive'],folder))
            print(sid,angle,'aligned',aligned,'proxy',round(e['none'],3),round(e['adaptive'],3),flush=True)
    if not rows: raise RuntimeError('No valid paired images')
    with (OUT/'paired_gaze.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (OUT/'pair_rejections.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['subject','angle','reason']); w.writerows(rejected)
    summary={'reference_subjects':len(refs),'valid_pairs':len(rows)//4,'rejected_pairs':len(rejected),'subjects_valid':len({r['subject'] for r in rows}),'modes':{}}
    for mode in ('none','fixed','adaptive','hard'):
        a=[r for r in rows if r['mode']==mode]
        summary['modes'][mode]={k:float(np.mean([r[k] for r in a])) for k in ['proxy_vertical_error','roi_mae','correction_ms','preprocess_ms']}
    (OUT/'paired_summary.json').write_text(json.dumps(summary,indent=2))
    # Best and worst relative change, explicitly labeled, plus middle case.
    scores.sort(key=lambda t:t[0])
    selected=[scores[0],scores[len(scores)//2],scores[-1]]
    for label,(_,folder) in zip(['worst','median','best'],selected):
        cv.imwrite(str(OUT/f'paired_{label}.png'),cv.imread(str(folder/'comparison.png')))
    (OUT/'selected_cases.json').write_text(json.dumps({label:folder.name for label,(_,folder) in zip(['worst','median','best'],selected)}))
    fig,ax=plt.subplots(figsize=(8,4.5))
    modes=list(summary['modes'])
    ax.bar(modes,[summary['modes'][m]['proxy_vertical_error'] for m in modes])
    ax.set_ylabel('Mean vertical error proxy / ROI height'); ax.set_title('Actual paired gaze images (projection proxy)')
    fig.tight_layout(); fig.savefig(OUT/'paired_error.png',dpi=160); plt.close(fig)
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
