"""Conservative classical displacement field; no learned or generative model."""
import cv2 as cv
import numpy as np
from time import perf_counter
from vision import localize

def displacement(box,center,dy):
    x,y,w,h=box
    cx,cy=np.asarray(center,dtype=float)-[x,y]
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    # Limit support to the central iris neighborhood and the ROI boundaries.
    rx=max(1.,min(.23*w,cx,w-1-cx))
    ry=max(1.,min(.23*h,cy,h-1-cy))
    r=np.hypot((xx-cx)/rx,(yy-cy)/ry)
    # C1 continuous compact support with a small flat center.
    t=np.clip((1-r)/.8,0,1)
    mask=t*t*(3-2*t)
    # |d(mask)/dy| <= 1.5/(.8*ry). Keep the mapping monotone.
    actual=float(np.clip(dy,-.32*ry,.32*ry))
    if abs(actual)<.5: actual=0.
    mask[[0,-1],:]=0
    mask[:,[0,-1]]=0
    return xx,yy,(actual*mask).astype(np.float32),actual

def warp_conservative(image,box,center,dy):
    x,y,w,h=box
    xx,yy,field,actual=displacement(box,center,dy)
    roi=image[y:y+h,x:x+w]
    remap_y=(yy-field).astype(np.float32)
    shifted=cv.remap(roi,xx,remap_y,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
    out=image.copy()
    out[y:y+h,x:x+w]=shifted
    return out,actual

def correct_conservative(image,boxes,reference,method='gradient'):
    start=perf_counter()
    g=image if image.ndim==2 else cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    out=image.copy(); diagnostics=[]
    for b,target in zip(boxes,reference):
        x,y,w,h=b
        c=localize(g,b,method)
        requested=float(target*h-(c[1]-y))
        out,actual=warp_conservative(out,b,c,requested)
        diagnostics.append(dict(requested=requested,actual=actual))
    return out,(perf_counter()-start)*1000,diagnostics
