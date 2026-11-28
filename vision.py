import cv2 as cv
import numpy as np
from time import perf_counter

# All processing is classical image analysis. Haar cascades are boosted classifiers.
FACE=cv.CascadeClassifier(cv.data.haarcascades+'haarcascade_frontalface_default.xml')
EYE=cv.CascadeClassifier(cv.data.haarcascades+'haarcascade_eye.xml')

def eye_boxes(gray):
    faces=FACE.detectMultiScale(gray,1.1,4,minSize=(70,70))
    if len(faces)==0: return []
    x,y,w,h=map(int,max(faces,key=lambda r:r[2]*r[3]))
    upper=gray[y+int(.12*h):y+int(.65*h),x:x+w]
    oy=y+int(.12*h)
    found=EYE.detectMultiScale(upper,1.1,3,minSize=(max(12,int(w*.12)),)*2)
    boxes=[]
    for side in (0,1):
        candidates=[r for r in found if (r[0]+r[2]/2>=w/2)==bool(side)]
        if not candidates: continue
        ex,ey,ew,eh=map(int,max(candidates,key=lambda r:r[2]*r[3]))
        boxes.append((x+ex,oy+ey,ew,eh))
    return boxes

def projection(roi):
    g=cv.GaussianBlur(roi,(5,5),0).astype(float)
    h,w=g.shape
    # Dark-pixel projections, with border suppression and a central search window.
    d=np.maximum(0,np.percentile(g,70)-g)
    d*=np.outer(np.hanning(h),np.hanning(w))
    return np.array([np.argmax(d.sum(0)),np.argmax(d.sum(1))],float)

def gradient(roi):
    h,w=roi.shape
    rw=40; rh=max(12,round(h*rw/w))
    g=cv.GaussianBlur(cv.resize(roi,(rw,rh)),(3,3),0).astype(np.float32)
    gx=cv.Sobel(g,cv.CV_32F,1,0,ksize=3); gy=cv.Sobel(g,cv.CV_32F,0,1,ksize=3)
    mag=np.hypot(gx,gy)
    valid=mag>max(1.,float(mag.mean()+.5*mag.std()))
    yy,xx=np.nonzero(valid)
    if not len(xx): return projection(roi)
    ux=gx[valid]/mag[valid]; uy=gy[valid]/mag[valid]
    cy,cx=np.mgrid[round(.18*rh):round(.83*rh),round(.12*rw):round(.88*rw)]
    cx=cx.ravel(); cy=cy.ravel()
    dx=xx[None,:]-cx[:,None]; dy=yy[None,:]-cy[:,None]
    dot=(dx*ux+dy*uy)/np.maximum(1.,np.hypot(dx,dy))
    score=np.mean(np.maximum(0,dot)**2,axis=1)
    weight=(255-g[cy,cx])/255
    i=np.argmax(score*(.15+.85*weight))
    return np.array([(cx[i]+.5)*w/rw-.5,(cy[i]+.5)*h/rh-.5])

METHODS={'projection':projection,'gradient':gradient}

def localize(gray,box,method='gradient'):
    x,y,w,h=box
    # Same crop for all methods.
    return METHODS[method](gray[y:y+h,x:x+w])+[x,y]

def warp_eye(image,box,center,dy,feather=True):
    x,y,w,h=box
    roi=image[y:y+h,x:x+w]
    cx,cy=np.asarray(center)-[x,y]
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    rx=max(3.,.34*w); ry=max(3.,.34*h)
    r=np.sqrt(((xx-cx)/rx)**2+((yy-cy)/ry)**2)
    t=np.clip(1-r,0,1)
    weight=t*t*(3-2*t) if feather else (r<1).astype(np.float32)
    # A smooth inverse displacement field, unchanged outside ellipse.
    shifted=cv.remap(roi,xx,(yy-float(dy)*weight).astype(np.float32),cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
    out=image.copy(); out[y:y+h,x:x+w]=shifted
    return out

def correct(gray_or_bgr,boxes,reference,mode='adaptive',method='gradient'):
    start=perf_counter()
    gray=gray_or_bgr if gray_or_bgr.ndim==2 else cv.cvtColor(gray_or_bgr,cv.COLOR_BGR2GRAY)
    out=gray_or_bgr.copy()
    for b,target in zip(boxes,reference):
        x,y,w,h=b; c=localize(gray,b,method)
        current=(c[1]-y)/h
        dy=-.09*h if mode=='fixed' else np.clip((target-current)*h,-.18*h,.18*h)
        out=warp_eye(out,b,c,dy,feather=mode!='hard')
    return out,(perf_counter()-start)*1000
