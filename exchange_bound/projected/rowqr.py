"""Row-space least squares for programs with many Gram coefficients.
The two orthogonal decompositions avoid
squaring the condition number of either block.
"""
import numpy as np,scipy.linalg as la
from scipy.linalg.lapack import dormqr

def factor(a):
    q,cols=a.shape
    assert q>=cols
    (Q,tau),R=la.qr(a,mode='raw',overwrite_a=True,check_finite=False)
    def apply(v,tr='T'):
        y,work,info=dormqr('L',tr,Q,tau,v.reshape(-1,1),max(16384,4*cols),overwrite_c=1)
        if info:raise ValueError('dormqr')
        return y.ravel()
    return R,apply

def make(V,A,z,qr=True,debug=False):
    # W=[V.T;I]=QRD, D diagonal. For fixed h, project [-mean; d-Ah]
    # on W to get [dx-mean; r]. The reduced h problem has matrix
    # [R^-T D^-1 A; diag(z)]. All transforms use both legs of QR.
    m,p=V.shape
    n=len(z)
    scale=np.sqrt(1.+np.einsum('ij,ij->i',V,V))
    W=np.empty((p+m,m),order='F')
    np.divide(V.T,scale,out=W[:p])
    W[p:]=0.
    W[p:].flat[::m+1]=1./scale
    R,apply=factor(W)
    del W
    T=np.empty((m+n,n),order='F')
    v=A.toarray(order='F')
    v/=scale[:,None]
    T[:m]=la.solve_triangular(R,v,trans='T',overwrite_b=True,check_finite=False)
    del v
    T[m:]=0.
    T[m:].flat[::n+1]=z
    hscale=np.sqrt(np.einsum('ij,ij->j',T,T))
    T/=hscale
    H,cross=factor(T)
    del T
    if debug:print('QR diag',abs(R.diagonal()).min(),abs(H.diagonal()).min(),flush=True)
    def project(d,e,mean):
        v=apply(np.r_[-mean,d])[:m]
        g=cross(np.r_[v,e])
        dh=la.solve_triangular(H,g[:n],check_finite=False)/hscale
        g[:n]=0.
        t=cross(g,'N')[:m]
        r=la.solve_triangular(R,t,check_finite=False)/scale
        u=apply(np.r_[t,np.zeros(p)],'N')
        return mean+u[:p],dh,r
    return project
