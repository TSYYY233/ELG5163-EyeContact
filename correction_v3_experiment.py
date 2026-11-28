"""Correction follow-up: fast localizer, independent template-based proxy, subgroup checks.
No new tuning of warp parameters, no automatic eye-corner labels used as truth.
"""
from pathlib import Path
import csv,json,time
import cv2 as cv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vision import localize,warp_eye,correct
from vision_v2 import warp_conservative
from localizers_v3 import fast_gradient
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results_v3'
# Exploratory visible spectacles labels from reference contact sheet, not official dataset metadata.
GLASSES={'0001','0008','0010','0011','0016','0017','0022','0023','0026','0028','0032','0034','0037','0041','0043','0046','0050'}
def gray(im):return cv.cvtColor(im,cv.COLOR_BGR2GRAY)
def fast_center(g,b):
    x,y,w,h=b
    return fast_gradient(g[y:y+h,x:x+w])+[x,y]
def apply(img,boxes,targets,method):
    g=gray(img); out=img.copy()
    for b,tar in zip(boxes,targets):
        x,y,w,h=b
        c=fast_center(g,b) if method=='fast' else localize(g,b)
        out,_=warp_conservative(out,b,c,tar*h-(c[1]-y))
    return out
def template_setup(ref,b):
    x,y,w,h=b; roi=ref[y:y+h,x:x+w]
    # Reference template defined by dark centroid, not gradient or projection.
    from localizers_v3 import dark_centroid
    c=dark_centroid(roi); cx,cy=np.round(c).astype(int)
    rx=max(2,round(w*.09)); ry=max(2,round(h*.09))
    cx=int(np.clip(cx,rx,w-rx-1));cy=int(np.clip(cy,ry,h-ry-1))
    patch=roi[cy-ry:cy+ry+1,cx-rx:cx+rx+1].copy()
    if patch.std()<5:return None
    return patch,cx,cy,rx,ry
def template_error(frame,b,setup):
    if setup is None:return None
    x,y,w,h=b; roi=frame[y:y+h,x:x+w]
    patch,cx,cy,rx,ry=setup
    response=cv.matchTemplate(roi,patch,cv.TM_CCOEFF_NORMED)
    # Search close to reference, not the whole face. Same window across all methods.
    loX=max(0,cx-rx-round(.20*w)); hiX=min(response.shape[1],cx-rx+round(.20*w)+1)
    loY=max(0,cy-ry-round(.25*h)); hiY=min(response.shape[0],cy-ry+round(.25*h)+1)
    window=response[loY:hiY,loX:hiX]
    if window.size==0:return None
    _,v,_,p=cv.minMaxLoc(window)
    return abs(p[1]+loY+ry-cy)/h,float(v)
def main():
    cv.setNumThreads(1)
    rows=[]; timings=[]
    for split,base in [('development',ROOT/'results'),('heldout',ROOT/'results_holdout')]:
        with (base/'paired_gaze.csv').open(newline='') as f:
            aligned={(r['subject'],int(r['angle'])):r['aligned']=='True' for r in csv.DictReader(f)}
        for folder in sorted((base/'pairs').iterdir()):
            sid,angle=folder.name.split('_'); angle=int(angle)
            src,ref=[cv.imread(str(folder/(n+'.png'))) for n in ['input','reference']]
            g,r=gray(src),gray(ref); boxes=json.loads((folder/'boxes.json').read_text())
            target=[(localize(r,b)[1]-b[1])/b[3] for b in boxes]
            z=[localize(r,b,'projection')[1] for b in boxes]
            setup=[template_setup(r,b) for b in boxes]
            full=apply(src,boxes,target,'full')
            # Same reference calibration for both: isolate current-frame localization speed.
            rng=np.random.default_rng(100+int(sid)+angle)
            for trial in range(5):
                order=['full','fast'];rng.shuffle(order)
                for name in order:
                    t=time.perf_counter(); im=apply(src,boxes,target,name);ms=(time.perf_counter()-t)*1000
                    timings.append(dict(split=split,case=folder.name,method=name,trial=trial,ms=ms))
                    if name=='fast': fast=im
            assert np.array_equal(full,cv.imread(str(folder/'conservative.png')))
            cv.imwrite(str(folder/'fast_conservative.png'),fast)
            frames={'none':src,'fixed':cv.imread(str(folder/'fixed.png')),'adaptive':cv.imread(str(folder/'adaptive.png')),'hard':cv.imread(str(folder/'hard.png')),'conservative':full,'fast_conservative':fast}
            for mode,im in frames.items():
                a=gray(im)
                pe=np.mean([abs(localize(a,b,'projection')[1]-yy)/b[3] for b,yy in zip(boxes,z)])
                vals=[template_error(a,b,s) for b,s in zip(boxes,setup)]
                ncc_valid=all(v is not None for v in vals)
                # Save both match strength and location; don't discard low scores after seeing results.
                rows.append(dict(split=split,case=folder.name,subject=sid,angle=angle,aligned=aligned[(sid,angle)],glasses=sid in GLASSES,mode=mode,projection_proxy=float(pe),template_proxy=float(np.mean([v[0] for v in vals])) if ncc_valid else '',template_ncc=float(np.mean([v[1] for v in vals])) if ncc_valid else '',mae_change=float(np.mean(np.abs(a.astype(float)-g)))))
    for name,rr in [('correction.csv',rows),('correction_timing.csv',timings)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    modes=['none','fixed','adaptive','hard','conservative','fast_conservative']
    summary={'groups':{},'timing':{},'glasses_label_note':'Exploratory visual classification of reference thumbnails, not official labels; subject 0008 reference crop/registration failed. Not a causal comparison.'}
    for split in ['development','heldout']:
        for group in ['all','aligned_only','glasses','no_glasses','minus10','plus10']:
            a=[r for r in rows if r['split']==split and (group=='all' or (group=='aligned_only' and r['aligned']) or (group=='glasses' and r['glasses']) or (group=='no_glasses' and not r['glasses']) or (group=='minus10' and r['angle']==-10) or (group=='plus10' and r['angle']==10))]
            # Same denominator per mode, template setup missingness identical across modes.
            summary['groups'][split+'|'+group]={}
            for m in modes:
                q=[r for r in a if r['mode']==m]; t=[r for r in q if r['template_proxy']!='']
                if q:summary['groups'][split+'|'+group][m]={'n':len(q),'subjects':len({r['subject'] for r in q}),'projection':float(np.mean([r['projection_proxy'] for r in q])),'template_n':len(t),'template':float(np.mean([r['template_proxy'] for r in t])) if t else None,'ncc':float(np.mean([r['template_ncc'] for r in t])) if t else None}
        for m in ['full','fast']:
            a=[r['ms'] for r in timings if r['split']==split and r['method']==m]
            summary['timing'][split+'|'+m]={'median_ms':float(np.median(a)),'mean_ms':float(np.mean(a)),'p95_ms':float(np.percentile(a,95)),'n':len(a)}
    (OUT/'correction_summary.json').write_text(json.dumps(summary,indent=2))
    fig,ax=plt.subplots(figsize=(8,4.5)); x=np.arange(len(modes)); g=summary['groups']['heldout|all']
    ax.bar(x-.18,[g[m]['projection'] for m in modes],.36,label='Projection proxy')
    ax.bar(x+.18,[g[m]['template'] for m in modes],.36,label='Template proxy')
    ax.set_xticks(x,['Input','Fixed','V1','Hard','V2','Fast V2']);ax.set_ylabel('Normalized vertical offset proxy');ax.legend();fig.tight_layout();fig.savefig(OUT/'correction_proxies.png',dpi=160);plt.close(fig)
    print(json.dumps({'heldout':summary['groups']['heldout|all'],'timing':summary['timing']},indent=2))
if __name__=='__main__':main()
