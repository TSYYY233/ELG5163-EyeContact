from pathlib import Path
import csv,json,time
import cv2 as cv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vision import eye_boxes
from localizers_v3 import METHODS,fast_gradient
from experiment import label
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results_v3'; OUT.mkdir(exist_ok=True)
cv.setNumThreads(1)
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
def transform(g,cond,rng):
    if cond=='dark':return np.uint8(np.clip(g.astype(float)*.55,0,255))
    if cond=='bright':return np.uint8(np.clip(g.astype(float)*1.35+15,0,255))
    if cond=='noise':return np.uint8(np.clip(g.astype(float)+rng.normal(0,12,g.shape),0,255))
    if cond=='blur':return cv.GaussianBlur(g,(7,7),1.5)
    return g
def main():
    files=sorted((ROOT/'data'/'bioid').rglob('*.pgm'))
    labs={p.stem:p for p in (ROOT/'data').rglob('*.eye')}
    files=[p for p in files if p.stem in labs]
    dev=set(np.random.default_rng(5163).choice(len(files),300,replace=False).tolist())
    test=[p for i,p in enumerate(files) if i not in dev]
    rng=np.random.default_rng(731)
    conds=['original','dark','bright','noise','blur']
    rows=[]; cover=[]; counts={c:0 for c in conds}
    # Warm-up each method, then interleave identical inputs in random method order.
    for f in METHODS.values(): f(np.random.default_rng(0).integers(0,256,(40,40),dtype=np.uint8))
    for i,p in enumerate(test):
        g=cv.imread(str(p),0); gt=label(labs[p.stem]); gt=gt[np.argsort(gt[:,0])]
        iod=float(np.linalg.norm(gt[0]-gt[1])); boxes=eye_boxes(g)
        for cond in conds:
            im=transform(g,cond,rng); bb=boxes if cond=='original' else eye_boxes(im)
            counts[cond]+=len(bb)==2
            cover.append(dict(image=p.stem,condition=cond,two_eye=int(len(bb)==2)))
            if len(boxes)!=2: continue
            for j,(x,y,w,h) in enumerate(boxes):
                roi=im[y:y+h,x:x+w]
                names=list(METHODS);rng.shuffle(names)
                for name in names:
                    t=time.perf_counter(); c=METHODS[name](roi)+[x,y]; elapsed=(time.perf_counter()-t)*1000
                    rows.append(dict(image=p.stem,condition=cond,eye=j,method=name,error=float(np.linalg.norm(c-gt[j])/iod),ms=elapsed,x=c[0],y=c[1],gt_x=gt[j,0],gt_y=gt[j,1]))
        if (i+1)%100==0: print(i+1,'/',len(test),flush=True)
    save('localization.csv',rows);save('coverage.csv',cover)
    summary={'available':len(files),'development_images':len(dev),'test_images':len(test),'test_split':'image-disjoint; subject identity unavailable','conditional_two_eye_images':sum(r['two_eye'] for r in cover if r['condition']=='original'),'coverage':{c:counts[c]/len(test) for c in conds},'metrics':{}}
    for cond in conds:
        for m in METHODS:
            a=[r for r in rows if r['condition']==cond and r['method']==m]; errors=np.array([r['error'] for r in a]); times=np.array([r['ms'] for r in a])
            by={}
            for r in a: by.setdefault(r['image'],[]).append(r['error'])
            worse=np.array([max(e) for e in by.values()])
            summary['metrics'][cond+'|'+m]={'eyes':len(errors),'faces':len(worse),'mean':float(errors.mean()),'median':float(np.median(errors)),'median_ms':float(np.median(times)),'mean_ms':float(times.mean()),'p95_ms':float(np.percentile(times,95)),'emax_005':float(np.mean(worse<=.05)),'emax_010':float(np.mean(worse<=.10)),'emax_025':float(np.mean(worse<=.25)),'all_input_success_005':float(np.sum(worse<=.05)/len(test))}
    # Compare fast and exhaustive search per eye, conditional on original boxes.
    a={(r['image'],r['eye']):r for r in rows if r['condition']=='original' and r['method']=='Gradient'}
    b={(r['image'],r['eye']):r for r in rows if r['condition']=='original' and r['method']=='Fast gradient'}
    ds=np.array([np.hypot(a[k]['x']-b[k]['x'],a[k]['y']-b[k]['y']) for k in a])
    summary['fast_agreement']={'within_1_pixel':float(np.mean(ds<=1)),'mean_pixel_difference':float(ds.mean())}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    fig,ax=plt.subplots(figsize=(8,4.5)); x=np.arange(len(conds)); width=.15
    for i,m in enumerate(METHODS):ax.bar(x+(i-2)*width,[summary['metrics'][c+'|'+m]['emax_005']*100 for c in conds],width,label=m)
    ax.set_xticks(x,conds);ax.set_ylabel('Faces with max normalized error <= 0.05 (%)');ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(OUT/'robustness.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for m in METHODS:
        z=summary['metrics']['original|'+m];ax.scatter(z['median_ms'],z['emax_005']*100,s=50);ax.annotate(m,(z['median_ms'],z['emax_005']*100),xytext=(5,5),textcoords='offset points')
    ax.set_xscale('log');ax.set_xlabel('Median localization time per eye (ms, log scale)');ax.set_ylabel('Both eyes within 0.05 IOD (%)');ax.set_xlim(left=.001);fig.tight_layout();fig.savefig(OUT/'speed_accuracy.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));thresholds=np.linspace(0,.25,101)
    for m in METHODS:
        by={}
        for r in rows:
            if r['condition']=='original' and r['method']==m:by.setdefault(r['image'],[]).append(r['error'])
        e=np.array([max(v) for v in by.values()]);ax.plot(thresholds,[np.mean(e<=t)*100 for t in thresholds],label=m)
    ax.set_xlabel('Max normalized error threshold');ax.set_ylabel('Cumulative success (%)');ax.legend();fig.tight_layout();fig.savefig(OUT/'cdf.png',dpi=160);plt.close(fig)
    print(json.dumps({m:summary['metrics']['original|'+m] for m in METHODS},indent=2),flush=True)
if __name__=='__main__':main()
