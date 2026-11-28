"""Classical eye-center baselines and coarse-to-fine radial-gradient search."""
import numpy as np
import cv2 as cv
from vision import projection,gradient

def roi_center(roi):
    h,w=roi.shape
    return np.array([(w-1)/2,(h-1)/2])

def dark_centroid(roi):
    g=cv.GaussianBlur(roi,(5,5),0).astype(np.float32)
    h,w=g.shape
    weight=np.maximum(0,np.percentile(g,25)-g)*np.outer(np.hanning(h),np.hanning(w))
    if weight.sum()<1e-6: return roi_center(roi)
    y,x=np.mgrid[:h,:w]
    return np.array([(x*weight).sum()/weight.sum(),(y*weight).sum()/weight.sum()])

def fast_gradient(roi,step=3):
    h,w=roi.shape
    rw=40; rh=max(12,round(h*rw/w))
    g=cv.GaussianBlur(cv.resize(roi,(rw,rh)),(3,3),0).astype(np.float32)
    gx=cv.Sobel(g,cv.CV_32F,1,0,ksize=3); gy=cv.Sobel(g,cv.CV_32F,0,1,ksize=3)
    mag=np.hypot(gx,gy)
    valid=mag>max(1.,float(mag.mean()+.5*mag.std()))
    yy,xx=np.nonzero(valid)
    if not len(xx): return projection(roi)
    xx=xx.astype(np.float32); yy=yy.astype(np.float32)
    ux=gx[valid]/mag[valid]; uy=gy[valid]/mag[valid]
    ymin,ymax=round(.18*rh),round(.83*rh)
    xmin,xmax=round(.12*rw),round(.88*rw)
    def best(cx,cy):
        dx=xx[None,:]-cx[:,None].astype(np.float32)
        dy=yy[None,:]-cy[:,None].astype(np.float32)
        dot=(dx*ux+dy*uy)/np.maximum(1.,np.hypot(dx,dy))
        score=np.mean(np.maximum(0,dot)**2,axis=1)
        score*=.15+.85*(255-g[cy,cx])/255
        k=int(np.argmax(score))
        return int(cx[k]),int(cy[k])
    if step==1:
        cy,cx=np.mgrid[ymin:ymax,xmin:xmax]
        a,b=best(cx.ravel(),cy.ravel())
    else:
        cy,cx=np.mgrid[ymin:ymax:step,xmin:xmax:step]
        a,b=best(cx.ravel(),cy.ravel())
        cy,cx=np.mgrid[max(ymin,b-step):min(ymax,b+step+1),max(xmin,a-step):min(xmax,a+step+1)]
        a,b=best(cx.ravel(),cy.ravel())
    return np.array([(a+.5)*w/rw-.5,(b+.5)*h/rh-.5])

METHODS={'ROI center':roi_center,'Dark centroid':dark_centroid,'Projection':projection,'Gradient':gradient,'Fast gradient':fast_gradient}
