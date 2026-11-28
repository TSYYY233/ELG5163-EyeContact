from pathlib import Path
import csv,json
import cv2 as cv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vision import localize
from vision_v2 import correct_conservative,displacement
ROOT=Path(__file__).resolve().parent; O=ROOT/'results'
def gray(im): return cv.cvtColor(im,cv.COLOR_BGR2GRAY)
def main():
    rows=[]; detail=[]
    for folder in sorted((O/'pairs').iterdir()):
        if not folder.is_dir(): continue
        src,ref=[cv.imread(str(folder/(n+'.png'))) for n in ['input','reference']]
        boxes=json.loads((folder/'boxes.json').read_text())
        g,r=gray(src),gray(ref)
        targets=[(localize(r,b)[1]-b[1])/b[3] for b in boxes]
        proxy=[localize(r,b,'projection')[1] for b in boxes]
        out,ms,diag=correct_conservative(src,boxes,targets)
        cv.imwrite(str(folder/'conservative.png'),out)
        frames={'none':src,'fixed':cv.imread(str(folder/'fixed.png')),'adaptive':cv.imread(str(folder/'adaptive.png')),'hard':cv.imread(str(folder/'hard.png')),'conservative':out}
        # Non-central region: outside fixed elliptical iris neighborhood. Pixel
        # change here measures preservation of surrounding pixels, not appearance.
        for mode,frame in frames.items():
            a=gray(frame); es=[]; maes=[]; exterior=[]
            for b,z in zip(boxes,proxy):
                x,y,w,h=b; c=localize(g,b)-[x,y]; yy,xx=np.mgrid[:h,:w]
                outside=((xx-c[0])/(.23*w))**2+((yy-c[1])/(.23*h))**2>1
                roi=a[y:y+h,x:x+w].astype(float)
                es.append(abs(localize(a,b,'projection')[1]-z)/h)
                maes.append(np.abs(roi-r[y:y+h,x:x+w]).mean())
                exterior.append(np.abs(roi-g[y:y+h,x:x+w])[outside].mean())
            rows.append(dict(case=folder.name,mode=mode,proxy=float(np.mean(es)),reference_mae=float(np.mean(maes)),exterior_change=float(np.mean(exterior))))
        for j,d in enumerate(diag):
            xx,yy,field,actual=displacement(boxes[j],localize(g,boxes[j]),d['requested'])
            jac=np.diff(yy-field,axis=0)
            assert jac.min()>0,'folding'
            assert np.all(field[0]==0) and np.all(field[-1]==0) and np.all(field[:,0]==0) and np.all(field[:,-1]==0)
            detail.append(dict(case=folder.name,eye=j,requested=d['requested'],actual=actual,min_vertical_jacobian=float(jac.min()),time_ms=ms))
        x=min(b[0] for b in boxes); y=min(b[1] for b in boxes)
        X=max(b[0]+b[2] for b in boxes); Y=max(b[1]+b[3] for b in boxes)
        tiles=[]
        for name,im in [('Reference',ref),('Input',src),('V1 adaptive',frames['adaptive']),('V2 conservative',out)]:
            tile=cv.resize(im[y:Y,x:X],(260,110))
            tile=cv.copyMakeBorder(tile,28,0,0,0,cv.BORDER_CONSTANT,value=(30,30,30))
            cv.putText(tile,name,(6,20),cv.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1,cv.LINE_AA)
            tiles.append(tile)
        cv.imwrite(str(folder/'comparison_v2.png'),np.hstack(tiles))
    for name,rr in [('v2_comparison.csv',rows),('v2_diagnostics.csv',detail)]:
        with (O/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    modes=['none','fixed','adaptive','hard','conservative']
    summary={m:{k:float(np.mean([r[k] for r in rows if r['mode']==m])) for k in ['proxy','reference_mae','exterior_change']} for m in modes}
    d={r['case']:r['proxy'] for r in rows if r['mode']=='none'}
    delta=[d[r['case']]-r['proxy'] for r in rows if r['mode']=='conservative']
    val={'cases':len(delta),'improved':int(np.sum(np.array(delta)>1e-9)),'unchanged':int(np.sum(np.abs(delta)<=1e-9)),'worse':int(np.sum(np.array(delta)<-1e-9)),'min_jacobian':min(r['min_vertical_jacobian'] for r in detail),'clipped_eyes':sum(abs(r['actual']-r['requested'])>.5 for r in detail),'eyes':len(detail),'mean_ms':float(np.mean([r['time_ms'] for r in detail])),'modes':summary}
    (O/'v2_summary.json').write_text(json.dumps(val,indent=2))
    cases=json.loads((O/'selected_cases.json').read_text())
    for label,case in cases.items():
        cv.imwrite(str(O/f'v2_{label}.png'),cv.imread(str(O/'pairs'/case/'comparison_v2.png')))
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.bar(modes,[summary[m]['proxy'] for m in modes]); ax.set_ylabel('Vertical error proxy / ROI height'); ax.set_title('Same 33 pairs: correction accuracy trade-off'); fig.tight_layout(); fig.savefig(O/'v2_proxy.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.bar(modes,[summary[m]['exterior_change'] for m in modes]); ax.set_ylabel('Mean absolute change outside central ellipse'); ax.set_title('Preservation of surrounding pixels'); fig.tight_layout(); fig.savefig(O/'v2_exterior.png',dpi=160); plt.close(fig)
    print(json.dumps(val,indent=2))
if __name__=='__main__': main()
