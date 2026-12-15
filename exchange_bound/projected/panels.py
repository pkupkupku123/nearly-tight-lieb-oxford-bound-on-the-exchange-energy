"""Shared panel quadrature for floating SDP discovery in very large bases.
Each block of rows uses a common physical k grid to form all pair matrices
at once. This code is independent of certificate verification.
"""
from __future__ import annotations
import math,time
import numpy as np
from numba import njit,prange
from scipy.fft import dct

@njit(cache=True,parallel=True)
def _poly(t,d):
    # t^2 exp(-t) L_j^3(2t), dynamically scaled beyond machine range.
    Z=np.empty((len(t),d))
    v=np.empty(d)
    for j in range(d): v[j]=math.sqrt(16./((j+1)*(j+2)*(j+3)))
    for i in prange(len(t)):
        u=t[i]
        ms=int(u/400.)
        a=0.
        b=u*u*math.exp(400.*ms-u)
        for j in range(d):
            if ms>0 and abs(b)>1.e32:
                b*=1.9151695967140057e-174
                a*=1.9151695967140057e-174
                ms-=1
            Z[i,j]=(v[j]*b if ms==0 else 0.)
            a,b=b,((2.*j+4.-2.*u)*b-(j+3.)*a)/(j+1.)
    return Z

def factors(k,x,b,P,limit=5_000_000):
    d,r=P.shape
    st=max(1,int(limit/(len(k)*d)))
    V=np.empty((len(x),r,len(k)))
    for f in range(0,len(x),st):
        t=k[None,:]/(b*x[f:f+st,None])
        Z=_poly(t.ravel(),d)
        V[f:f+st]=(Z@P).reshape(len(t),len(k),r).transpose(0,2,1)
        del Z
    return V

@njit(cache=True,parallel=True)
def pack(B,W,index,ix,jx,r):
    for m in prange(len(index)):
        i=ix[m]*r
        j=jx[m]*r
        s=0
        h=index[m]
        for a in range(r):
            B[h,s]=W[i+a,j+a]
            s+=1
            for c in range(a+1,r):
                B[h,s]=(W[i+a,j+c]+W[i+c,j+a])*.70710678118654752440
                s+=1

@njit(cache=True,parallel=True)
def gauss(n):
    # Reinsch-type differences. The variable t=1-x allows relative
    # accuracy at extreme nodes. Return twice the [0,1] abscissa.
    nodes=np.empty(n)
    weights=np.empty(n)
    for h in prange((n+1)//2):
        t=2.*math.sin((h+.75)*math.pi/(2.*n+1.))**2
        for it in range(7):
            a=1.
            v=0.
            for j in range(n):
                v=(j*v-(2*j+1)*t*a)/(j+1.)
                a+=v
            dx=n*(t*a-v)
            inc=a*t*(2.-t)/dx
            if abs(inc)<2.e-16*t or it==6:break
            t+=inc
        wt=2.*t*(2.-t)/(dx*dx)
        nodes[h]=t
        nodes[n-1-h]=2.-t
        weights[h]=wt
        weights[n-1-h]=wt
    return nodes,weights
def fejer(n):
    a=np.arange(n,dtype=float)
    y=2.*np.sin(.5*np.pi*(a+.5)/n)**2
    coeff=np.zeros_like(a)
    coeff[::2]=1./(1.-a[::2]**2)
    w=(2./n)*dct(coeff,type=3)
    return y,w

def rules(d,b,small,top,factor=1.,method='gauss',pad=14.):
    # Laguerre turning point and frequency estimates set quadrature size.
    # A final verification uses exact rational monomials with no quadrature.
    U=2*(d+2)+pad*(d+2)**(1./3)+18.
    K=U*top*b
    length=144.+2.13*math.sqrt(2.*(d+2)*U*top/small)+.54*K
    n=round(factor*length/(1 if method=='fejer' else 2))
    if method=='fejer':g,w=fejer(n)
    else:g,w=gauss(n)
    k=g*(.5*K)
    weights=w*(np.sin(k)/k)*(.5*K)
    return k,weights

def block(x,i,j,b,P,step=.49,cap=124,chunk=82,method='gauss',factor=1.,pad=14.,verbose=0):
    """Return symmetric coefficients in the ordering used by solver.S."""
    m=len(i)
    d,r=P.shape
    P=np.ascontiguousarray(P)
    B=np.empty((m,r*(r+1)//2))
    t=time.perf_counter()
    lo=0; work=0
    order=np.argsort(i,kind='stable')
    ii=i[order]
    while lo<len(x):
        hi=min(lo+cap,len(x),np.searchsorted(x,x[lo]*np.exp(step),side='right'))
        ids=order[np.searchsorted(ii,lo):np.searchsorted(ii,hi)]
        if len(ids):
            left,ip=np.unique(i[ids],return_inverse=True)
            right,jp=np.unique(j[ids],return_inverse=True)
            vals=np.union1d(left,right)
            k,w=rules(d,b,x[left[0]],x[left[-1]],factor,method,pad)
            N=len(k)
            H=factors(k,x[vals],b,P)
            G=np.ascontiguousarray((H[np.searchsorted(vals,left)]*w).reshape(-1,N))
            work+=len(vals)*N*2*d*r+len(left)*len(right)*r*r*N*2
            for start in range(0,len(right),chunk):
                stop=min(start+chunk,len(right))
                use=(jp>=start)&(jp<stop)
                sub=ids[use]
                Q=H[np.searchsorted(vals,right[start:stop])].reshape(-1,N)
                W=G@Q.T
                pack(B,W,sub,ip[use],jp[use]-start,r)
                del Q,W
            del H,G
            if verbose:
                print('panel',lo,hi,N,len(ids),'time',round(time.perf_counter()-t,1),flush=True)
        lo=hi
    print('quadrature',method,factor,'work %.3g'%(work*1e-12),'seconds',time.perf_counter()-t,flush=True)
    return B
