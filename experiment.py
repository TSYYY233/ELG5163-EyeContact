from pathlib import Path
import csv,json,time
import cv2 as cv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vision import eye_boxes,localize,warp_eye,correct
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
def save_csv(name,rows):
    if not rows: return
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def write(name,img): cv.imwrite(str(OUT/name),img)
def label(p):
    a=[s for s in p.read_text().splitlines() if s.strip() and not s.startswith('#')]
    return np.array(list(map(float,a[-1].split()))).reshape(2,2)
def condition(g,name):
    if name=='dark': return np.uint8(np.clip(g.astype(float)*.55,0,255))
    if name=='bright': return np.uint8(np.clip(g.astype(float)*1.35+15,0,255))
    return g
def main():
    files=sorted((ROOT/'data').rglob('*.pgm'))
    labs={p.stem:p for p in (ROOT/'data').rglob('*.eye')}
    files=[p for p in files if p.stem in labs]
    if not files: raise RuntimeError('No matching BioID images and labels found')
    rng=np.random.default_rng(5163)
    chosen=[files[i] for i in sorted(rng.choice(len(files),min(300,len(files)),replace=False))]
    rows=[]; coverage=[]; synth=[]; examples=[]; corrections=[]
    for k,p in enumerate(chosen):
        g=cv.imread(str(p),0); gt=label(labs[p.stem])
        gt=gt[np.argsort(gt[:,0])]
        scale=np.linalg.norm(gt[0]-gt[1])
        if g is None or scale<1: continue
        boxes=eye_boxes(g)
        for cond in ['original','dark','bright']:
            img=condition(g,cond)
            t=time.perf_counter(); bb=eye_boxes(img); det_ms=(time.perf_counter()-t)*1000
            coverage.append(dict(image=p.stem,condition=cond,eyes_detected=len(bb),detection_ms=det_ms))
            # Lock original ROIs across brightness conditions to isolate localizer robustness.
            if len(boxes)!=2: continue
            for j,b in enumerate(boxes):
                x,y,w,h=b
                for method in ['projection','gradient']:
                    t=time.perf_counter(); c=localize(img,b,method); ms=(time.perf_counter()-t)*1000
                    rows.append(dict(image=p.stem,eye=j,condition=cond,method=method,
                        error_iod=float(np.linalg.norm(c-gt[j])/scale),error_width=float(np.linalg.norm(c-gt[j])/w),ms=ms,
                        x=c[0],y=c[1],gt_x=gt[j,0],gt_y=gt[j,1]))
        if len(boxes)!=2: continue
        if len(examples)<8:
            canv=cv.cvtColor(g,cv.COLOR_GRAY2BGR)
            for j,b in enumerate(boxes):
                x,y,w,h=b; cv.rectangle(canv,(x,y),(x+w,y+h),(180,180,180),1)
                for c,col in [(gt[j],(0,255,0)),(localize(g,b,'projection'),(0,165,255)),(localize(g,b,'gradient'),(255,150,0))]:
                    cv.circle(canv,tuple(np.round(c).astype(int)),2,col,-1)
            examples.append(canv)
        # Synthetic perturbation only: original real eye image serves as reference.
        # Known artificial downward offset, fixed ROIs, independently labeled reference.
        targets=[(localize(g,b)[1]-b[1])/b[3] for b in boxes]
        for frac in [.04,.09,.14]:
            inp=g.copy()
            for j,b in enumerate(boxes):
                inp=warp_eye(inp,b,gt[j],frac*b[3])
            for mode in ['none','fixed','adaptive','hard']:
                out,ms=(inp,0.) if mode=='none' else correct(inp,boxes,targets,mode)
                # Image reconstruction to unmodified reference, not a real gaze metric.
                mae=np.mean([np.mean(np.abs(out[y:y+h,x:x+w].astype(float)-g[y:y+h,x:x+w])) for x,y,w,h in boxes])
                # Use alternative localizer for proxy only; not independent manual truth.
                err=np.mean([abs(localize(out,b,'projection')[1]-gt[j,1])/b[3] for j,b in enumerate(boxes)])
                synth.append(dict(image=p.stem,shift_fraction=frac,mode=mode,roi_mae=mae,proxy_vertical_error=err,ms=ms))
                if mode=='adaptive' and frac==.09 and len(corrections)<4:
                    fixed,_=correct(inp,boxes,targets,'fixed'); hard,_=correct(inp,boxes,targets,'hard')
                    crops=[]
                    for frame in [g,inp,fixed,out,hard]:
                        x,y,w,h=boxes[0]; crops.append(cv.resize(frame[y:y+h,x:x+w],(160,160)))
                    corrections.append(np.hstack(crops))
        if k%30==0: print('processed',k+1,'/',len(chosen),flush=True)
    save_csv('localization.csv',rows); save_csv('detection.csv',coverage); save_csv('synthetic_correction.csv',synth)
    if not rows: raise RuntimeError('No two-eye detections')
    summary={'images_sampled':len(chosen),'total_available':len(files),'paired_roi_images':len({r['image'] for r in rows}),'localization':{},'detection':{},'synthetic':{}}
    for cond in ['original','dark','bright']:
        det=[r for r in coverage if r['condition']==cond]
        summary['detection'][cond]={'two_eye_rate':float(np.mean([r['eyes_detected']==2 for r in det])),'mean_ms':float(np.mean([r['detection_ms'] for r in det]))}
        for method in ['projection','gradient']:
            a=[r for r in rows if r['method']==method and r['condition']==cond]
            e=np.array([r['error_iod'] for r in a])
            summary['localization'][cond+'_'+method]={'n':len(a),'mean_error_iod':float(e.mean()),'median_error_iod':float(np.median(e)),'within_0.1':float(np.mean(e<=.1)),'mean_ms':float(np.mean([r['ms'] for r in a]))}
    for mode in ['none','fixed','adaptive','hard']:
        a=[r for r in synth if r['mode']==mode]
        summary['synthetic'][mode]={'n':len(a),'mean_mae':float(np.mean([r['roi_mae'] for r in a])),'mean_proxy_error':float(np.mean([r['proxy_vertical_error'] for r in a])),'mean_ms':float(np.mean([r['ms'] for r in a]))}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    if examples: write('localization_examples.png',np.vstack([np.hstack(examples[i:i+2]) for i in range(0,len(examples)-1,2)]))
    if corrections: write('synthetic_examples.png',np.vstack(corrections))
    x=np.arange(3); fig,ax=plt.subplots(figsize=(8,4.5))
    for i,m in enumerate(['projection','gradient']):
        ax.bar(x+(i-.5)*.35,[summary['localization'][c+'_'+m]['mean_error_iod'] for c in ['original','dark','bright']],.35,label=m)
    ax.set_xticks(x,['Original','Dark (synthetic)','Bright (synthetic)']); ax.set_ylabel('Mean error / interocular distance'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'localization_error.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for m in ['none','fixed','adaptive','hard']:
        ax.plot([.04,.09,.14],[np.mean([r['roi_mae'] for r in synth if r['mode']==m and r['shift_fraction']==f]) for f in [.04,.09,.14]],marker='o',label=m)
    ax.set_xlabel('Artificial downward displacement / ROI height'); ax.set_ylabel('ROI mean absolute pixel error'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'synthetic_mae.png',dpi=160); plt.close(fig)
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
