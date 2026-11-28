import argparse
from pathlib import Path
import time,json
import cv2 as cv
import numpy as np
from vision import eye_boxes,localize,correct,warp_eye
from vision_v2 import correct_conservative,warp_conservative
from localizers_v3 import fast_gradient
from vision_v3 import correct_lid_constrained

ROOT=Path(__file__).resolve().parent

def apply(frame,boxes,target,mode):
    t=time.perf_counter()
    if len(boxes)!=2 or target is None: return frame.copy(),0.
    if mode=='lid_constrained':
        out,_,_=correct_lid_constrained(frame,boxes,target)
        return out,(time.perf_counter()-t)*1000
    if mode=='fast_conservative':
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY); out=frame.copy()
        for b,z in zip(boxes,target):
            x,y,w,h=b; c=fast_gradient(gray[y:y+h,x:x+w])+[x,y]
            out,_=warp_conservative(out,b,c,z*h-(c[1]-y))
        return out,(time.perf_counter()-t)*1000
    if mode=='conservative':
        out,ms,_=correct_conservative(frame,boxes,target)
        return out,ms
    if mode=='fixed':
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        out=frame.copy()
        for b,z in zip(boxes,target):
            x,y,w,h=b; c=localize(gray,b)
            dy=np.sign(z-(c[1]-y)/h)*.09*h
            out=warp_eye(out,b,c,dy)
        return out,(time.perf_counter()-t)*1000
    return correct(frame,boxes,target,mode)

def offline(case):
    folder=ROOT/'results'/'pairs'/case
    frame=cv.imread(str(folder/'input.png'))
    ref=cv.imread(str(folder/'reference.png'))
    if frame is None or ref is None: raise RuntimeError('Unknown offline case')
    boxes=json.loads((folder/'boxes.json').read_text())
    gray=cv.cvtColor(ref,cv.COLOR_BGR2GRAY)
    target=[(localize(gray,b)[1]-b[1])/b[3] for b in boxes]
    dest=ROOT/'results'/'demo_offline'; dest.mkdir(exist_ok=True)
    for mode in ['fixed','adaptive','conservative','fast_conservative','lid_constrained']:
        out,ms=apply(frame,boxes,target,mode)
        assert out.shape==frame.shape
        cv.imwrite(str(dest/f'{case}_{mode}.png'),out)
        print(f'{mode}: {ms:.2f} ms, output saved')
    assert np.array_equal(cv.imread(str(dest/f'{case}_conservative.png')),cv.imread(str(folder/'conservative.png')))
    assert np.array_equal(cv.imread(str(dest/f'{case}_fast_conservative.png')),cv.imread(str(folder/'fast_conservative.png')))
    print('Offline regression PASS: V2 and fast V2 outputs match saved experiments.')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--camera',type=int,default=0)
    ap.add_argument('--subject',default='test')
    ap.add_argument('--offline',metavar='CASE')
    args=ap.parse_args()
    if args.offline: return offline(args.offline)
    out=ROOT/'data'/'webcam'/args.subject/time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=True)
    cap=cv.VideoCapture(args.camera,cv.CAP_DSHOW)
    if not cap.isOpened(): raise RuntimeError('Could not open camera; try --camera 1')
    cap.set(cv.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT,480)
    target=None; mode='fast_conservative'; seq=0; calibrating=False; samples=[]
    print('C: calibrate while looking at camera; S: save pair; 1 fixed / 2 V1 / 3 V2 / 4 fast V2 / 5 V3; Q quit')
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY); t=time.perf_counter()
            boxes=eye_boxes(gray)
            if calibrating and len(boxes)==2:
                samples.append([(localize(gray,b)[1]-b[1])/b[3] for b in boxes])
                if len(samples)>=8:
                    target=np.median(samples,axis=0).tolist(); calibrating=False
                    cv.imwrite(str(out/'reference.png'),frame)
                    (out/'calibration.json').write_text(json.dumps({'targets':target,'samples':samples,'boxes':boxes},indent=2))
                    print('Calibrated',target)
            display,_=apply(frame,boxes,target,mode)
            elapsed=(time.perf_counter()-t)*1000
            view=np.hstack([frame,display])
            state=f'Calibrating {len(samples)}/8' if calibrating else ('Ready' if target is not None else 'Press C to calibrate')
            if len(boxes)!=2: state+=' | eyes not found'
            cv.putText(view,f'{mode} | {state} | {elapsed:.1f} ms',(8,25),cv.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1,cv.LINE_AA)
            cv.putText(view,'1 Fixed  2 V1  3 V2  4 Fast V2  5 V3  C Calibrate  S Save  Q Quit',(8,48),cv.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1,cv.LINE_AA)
            cv.imshow('Original (left) | corrected (right)',view)
            k=cv.waitKey(1)&255
            if k==ord('q') or k==27: break
            if k==ord('1'): mode='fixed'
            if k==ord('2'): mode='adaptive'
            if k==ord('3'): mode='conservative'
            if k==ord('4'): mode='fast_conservative'
            if k==ord('5'): mode='lid_constrained'
            if k==ord('c'): samples=[]; calibrating=True; target=None
            if k==ord('s') and target is not None and len(boxes)==2:
                seq+=1
                cv.imwrite(str(out/f'{seq:03d}_input.png'),frame)
                for name in ['fixed','adaptive','hard','conservative','fast_conservative','lid_constrained']:
                    im,_=apply(frame,boxes,target,name)
                    cv.imwrite(str(out/f'{seq:03d}_{name}.png'),im)
                (out/f'{seq:03d}_boxes.json').write_text(json.dumps(boxes))
                print('Saved',seq)
    finally:
        cap.release(); cv.destroyAllWindows()
if __name__=='__main__': main()
