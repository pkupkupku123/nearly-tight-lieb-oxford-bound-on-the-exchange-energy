"""Floating-point primal-dual solvers for search only."""
from __future__ import annotations
import numpy as np, scipy.linalg as la, scipy.sparse as sp
from scipy.linalg.blas import dsyrk
import time
from numba import njit, prange
import math
from . import rowqr

def idx(r):
    return np.triu_indices(r)
def S(m):
    r=m.shape[-1]
    i,j=idx(r)
    return m[...,i,j]*np.where(i==j,1.,np.sqrt(2.))
def U(v):
    p=v.shape[-1]
    r=(math.isqrt(8*p+1)-1)//2
    i,j=idx(r)
    out=np.empty(v.shape[:-1]+(r,r))
    u=v*np.where(i==j,1.,np.sqrt(.5))
    out[...,i,j]=u
    out[...,j,i]=u
    return out

@njit(parallel=True,cache=True,fastmath=True)
def expand(X,Y):
    d=Y.shape[-1]
    for a in prange(len(X)):
        t=0
        for i in range(d):
            Y[a,i,i]=X[a,t];t+=1
            for j in range(i+1,d):
                q=X[a,t]*math.sqrt(.5);t+=1
                Y[a,i,j]=q;Y[a,j,i]=q
@njit(parallel=True,cache=True,fastmath=True)
def pack(X,Y):
    d=X.shape[-1]
    for a in prange(len(X)):
        t=0
        for i in range(d):
            Y[a,t]=X[a,i,i];t+=1
            for j in range(i+1,d):
                Y[a,t]=(X[a,i,j]+X[a,j,i])*math.sqrt(.5);t+=1
def congruence(B,P,out=None,nchunk=0):
    """Compute svec(P.T@B_i@P) with two stacked products."""
    d,r=P.shape
    P=np.ascontiguousarray(P)
    n=len(B)
    if out is None:out=np.empty((n,r*(r+1)//2))
    st=nchunk or max(24,min(1200,int(12.e6/(d*d))))
    st=min(st,n)
    U=np.empty((st,d,d))
    V=np.empty((st,d,r))
    W=U if d==r else np.empty((st,r,r))
    for a in range(0,n,st):
        b=min(n-a,st)
        expand(B[a:a+b],U[:b])
        np.matmul(U[:b].reshape(-1,d),P,out=V[:b].reshape(-1,r))
        np.matmul(V[:b].transpose(0,2,1).reshape(-1,d),P,out=W[:b].reshape(-1,r))
        pack(W[:b],out[a:a+b])
    return out

def val(A): return np.cbrt(27*np.pi/2*A)

def sym(X): return .5*(X+X.T)

def rd(D,X):
    q=np.sqrt(1/D)
    return -la.eigvalsh(X*q[None,:]*q[:,None],check_finite=False)[0]

def normal(g,small=0.,extra=0.,mutate=True):
    """Equilibrated symmetric solve using the lower triangle."""
    n=len(g)
    if extra:
        g.flat[::n+1]+=extra
    scale=np.sqrt(np.maximum(np.diag(g),1.e-90))
    if not mutate:g=g.copy(order='F')
    g/=scale[:,None];g/=scale[None,:]
    reg=small
    if reg:g.flat[::n+1]+=reg
    try:
        chol=la.cho_factor(g,lower=True,check_finite=False,overwrite_a=False)
    except la.LinAlgError:
        for reg in (5.e-14,1.e-12,1.e-10,1.e-8):
            g.flat[::n+1]+=reg
            try:
                chol=la.cho_factor(g,lower=True,check_finite=False,overwrite_a=False)
                break
            except la.LinAlgError:pass
        else:raise
    def apply(a):
        v=scale if a.ndim==1 else scale[:,None]
        return la.cho_solve(chol,a/v,check_finite=False)/v
    return apply,reg

def controls(V,A,z,qr=False,debug=False):
    # V and A apply to nontrivial arcs. On h>=0 the two operators
    # are zero and diag(z), respectively.
    m,p=V.shape;n=A.shape[1]
    Ht=A.T.tocsr()
    g=Ht@A+sp.diags(z*z)
    if n<1500 or (p>500 and n<5000):
        inv,jh=normal(g.toarray(order='F'))
    else:
        scale=1./np.sqrt(np.maximum(g.diagonal(),1.e-96))
        g=g.multiply(scale[:,None]).multiply(scale).tocsc()
        jh=0.
        try:
            f=sp.linalg.splu(g,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=.01)
        except RuntimeError:
            jh=1.e-14
            f=sp.linalg.splu(g+sp.eye(n,format='csc')*jh,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=.01)
        def inv(v):
            s=scale if v.ndim==1 else scale[:,None]
            return s*f.solve(s*v)
    del g
    def lsH(y,z0):
        w=inv(Ht@y+z*z0)
        for _ in range(2):
            dw=inv(Ht@(y-A@w)+z*(z0-z*w))
            w+=dw
        return w
    # Form the projected matrix in residual coordinates for stability.
    J=inv(Ht@V)
    Z=np.zeros((n,p))
    step=256
    for i in range(0,p,step):
        col=slice(i,i+step)
        v=V[:,col];j=J[:,col]
        j+=inv(Ht@(v-A@j)-(z*z)[:,None]*j)
        Z[:,col]=-z[:,None]*j
        v-=A@j
    if qr:
        C=np.empty((m+n+p,p),order='F')
        C[:m]=V;C[m:m+n]=Z;C[m+n:]=0.
        C[m+n+np.arange(p),np.arange(p)]=1.
        (Q,tau),R=la.qr(C,mode='raw',overwrite_a=True,check_finite=False)
        from scipy.linalg.lapack import dormqr
        def projection(d,e,mean):
            a=lsH(d,e)
            v=np.r_[d-A@a,e-z*a,mean]
            t=dormqr('L','T',Q,tau,v[:,None],max(8192,4*p),overwrite_c=1)[0].ravel()
            dx=la.solve_triangular(R,t[:p],check_finite=False)
            t[:p]=0.
            v=dormqr('L','N',Q,tau,t[:,None],max(8192,4*p),overwrite_c=1)[0].ravel()
            da=lsH(v[:m],v[m:m+n])
            return dx,a+da-J@dx,v[:m]-A@da
    else:
        g=dsyrk(1.,V.T,lower=1)
        g=dsyrk(1.,Z.T,beta=1.,c=g,lower=1,overwrite_c=1)
        msolve,jp=normal(g,extra=1.)
        del g
        if debug:print('reg(H,X)',jh,jp,flush=True)
        def projection(d,e,mean):
            a=lsH(d,e)
            r=d-A@a;b=e-z*a
            x=msolve(V.T@r+Z.T@b+mean)
            prev=1.e100
            for _ in range(3):
                v=r-V@x;w=b-Z@x
                err=V.T@v+Z.T@w+(mean-x)
                dx=msolve(err)
                ln=np.linalg.norm(dx)
                if ln>prev:break
                x+=dx;prev=ln
                if ln<1.e-12*(1+np.linalg.norm(x)):break
            v=r-V@x;w=b-Z@x
            da=lsH(v,w)
            return x,a+da-J@x,v-A@da
    return projection

def gram(V,A,z,qr=False,debug=False):
    """Eliminate X in the saddle point equations."""
    m,p=V.shape
    Ht=A.T.tocsr()
    g=dsyrk(1.,V,lower=1)
    inv,reg=normal(g,extra=1.)
    del g
    P=inv(A.toarray(order='F'))
    g=Ht@P
    g.flat[::len(z)+1]+=z*z
    hsolve,reg2=normal(np.asfortranarray(sym(g)))
    del g
    if debug:print('reg(m,H)',reg,reg2,flush=True)
    def project(d,e,mean):
        def direction(rhs,eq):
            w=inv(rhs)
            dh=hsolve(Ht@w+eq)
            return w-P@dh,dh
        t=d-V@mean
        r,dh=direction(t,z*e)
        for _ in range(3):
            dx=mean+V.T@r
            res=d-V@dx-A@dh-r
            er=Ht@r+z*(e-z*dh)
            step,hstep=direction(res,er)
            if np.linalg.norm(step)>.5*np.linalg.norm(r):break
            r+=step
            dh+=hstep
        return mean+V.T@r,dh,r
    return project

def hsd(B,H,b,c,K,offset,mode='auto',tol=3.e-9,maxiter=110,verbose=1,mu0=None,s0=.01,x0=.3,
        qr=0.,late=0.,stepfrac=.985,init=None,blend=0.,
        sigma=.85,cent=0,flex=True,work=None):
    n=len(c);m=len(b);p=B.shape[1];r=len(K)
    tm=time.time()
    Ht=H.T.tocsr()
    if mode=='auto': mode='gram' if m<p*1.14 else 'controls'
    if mu0 is None:mu0=.05/(m+n)
    X=np.eye(r)*x0;h=np.zeros(n)
    s=np.maximum(s0,np.abs(b));y=mu0/s
    a=np.full(n,s0);w=mu0/a
    Z=np.eye(r)*(mu0/x0)
    tau=1.;kap=mu0
    if init is not None:
        M,g,t=init
        X+=M*blend
        h+=g*blend
        if blend>0:
            slack=B@S(M)+H@g-b
            s=np.maximum(s0,(1.-blend)*np.abs(b)+blend*np.maximum(0.,slack))
            y=mu0/s+np.maximum(0.,t)*blend
            a=s0+np.maximum(h,0.)
            w=mu0/a
            Z=mu0*la.inv(X)
    V=np.empty_like(B)
    best=1.e99;bestp=1.e99;out=None;hi=-1.e99
    def transform(mtx):return S(sym(T.T@mtx@T))
    al=1.
    for it in range(maxiter):
        xv=S(X);zv=S(Z)
        trueZ=K*tau-U(B.T@y)
        rd1=trueZ-Z
        rd2=c*tau-w-Ht@y
        rp=B@xv+H@h-b*tau-s;rh=h-a
        pval=c@h+np.sum(K*X);dval=y@b
        rg=dval-pval-kap
        sy=s@y+a@w;XZ=xv@zv;tk=tau*kap
        dual=max(abs(rd1).max(),abs(rd2).max())/tau;primal=max(abs(rp).max(),abs(rh).max())/tau
        gap=(sy+XZ+tk)/tau**2
        err=max(gap,primal*.025,dual*.025,abs(pval-dval)/tau)
        score=val(pval/tau+offset);dv=val(dval/tau+offset)
        ev=la.eigvalsh(trueZ)[0]/tau
        if verbose:
            print('%d p %.12f d %.12f gap %.2e s %.1e x %.1e rp %.1e rd %.1e ev %.1e tr %.3g tau %.2g t %.2f'%(
                it,score,dv,gap,sy/tau**2,XZ/tau**2,primal,dual,ev,np.trace(X)/tau,tau,time.time()-tm),flush=True)
        if work is not None and work.test(it,gap,err,tol):
            update=work.adapt(xv/tau,h/tau,y/tau,s/tau,gap,err)
            if update is not None:
                B,H,b,yn,sn=update
                y=yn*tau
                s=sn*tau
                Ht=H.T.tocsr()
                m=len(b)
                V=np.empty_like(B)
                best=1.e99;out=None;hi=-1.e99
                continue
        if err<best:
            best=err
            out=X/tau,h/tau,y/tau,Z/tau,dval/tau,err,it
        if err<tol or (it>30 and it-out[-1]>19) or not np.isfinite(err) or err>1.e15:break
        try:
            LX=la.cholesky(X,lower=True,check_finite=False)
            LZ=la.cholesky(Z,lower=True,check_finite=False)
        except la.LinAlgError: break
        u,D,vt=la.svd(LZ.T@LX,full_matrices=False,check_finite=False)
        T=LX@(vt.T/np.sqrt(D));Ti=LZ@(u/np.sqrt(D))
        congruence(B,T,V)
        kt=transform(K)
        dr=transform(rd1)
        wt=np.sqrt(y/s);z=np.sqrt(w/a)
        V*=wt[:,None]
        A=H.multiply(wt[:,None]).tocsr()
        # Switch to a backward-stable orthogonal solve in the ill-conditioned part.
        useqr=bool(qr>0. and (gap<qr or (flex and it>14 and gap<qr*30 and al<.09)))
        if useqr:qr=max(qr,gap*2.)
        method=(rowqr.make if mode=='rowqr' or (mode=='gram' and useqr) else gram if mode=='gram' else controls)
        try:solve=method(V,A,z,useqr,verbose>2)
        except la.LinAlgError:break
        x1,h1,v1=solve(wt*b,-c/z,-kt)
        den=kap/tau+v1@v1+np.dot(z*h1,z*h1)+x1@x1
        def direction(cs,ca,mean,cp,f):
            d0,h0,v0=solve(wt*(cs/y-f*rp),z*(ca/w-f*rh)-f*rd2/z,S(mean)-f*dr)
            num=cp/tau-f*rg+kt@d0+c@h0-b@(wt*v0)
            dt=num/den
            dk=(cp-kap*dt)/tau
            dx=U(d0+dt*x1);dh=h0+dt*h1
            dy=wt*(v0+dt*v1)
            da=f*rh+dh;dw=f*rd2+c*dt-Ht@dy
            # Enforce slack accuracy even far from an active constraint.
            # Dividing by a very small dual weight would lose precision.
            ds=f*rp+B@S(sym(T@dx@T.T))+H@dh-b*dt
            if late and dual<late:
                dz=transform(f*rd1+dt*K-U(B.T@dy))
                dz=U(dz)
            else:dz=mean-dx
            step=1./max(1.e-18,rd(D,dx),rd(D,dz),(-ds/s).max(),(-dy/y).max(),
                  (-da/a).max(),(-dw/w).max(),-dt/tau,-dk/kap)
            return dx,dh,ds,dy,da,dw,dz,dt,dk,step
        diag=np.diag(D)
        dx,dh,ds,dy,da,dw,dz,dt,dk,ap=direction(-s*y,-a*w,-diag,-tk,1.)
        mu=(sy+XZ+tk)/(m+n+r+1)
        ap=min(ap,1.)
        sig=min(sigma,max(1.e-6,(1.-ap)**3))
        R=dx@dz
        for damp in (1.,.2,0.):
            mean=np.diag(sig*mu/D-D)-damp*(R+R.T)/(D[:,None]+D[None,:])
            cand=direction(-s*y+sig*mu-damp*ds*dy,-a*w+sig*mu-damp*da*dw,
                     mean,-tk+sig*mu-damp*dt*dk,1. if cent else 1.-sig)
            if damp==0 or cand[-1]>.5*ap:break
        del solve
        dx,dh,ds,dy,da,dw,dz,dt,dk,step=cand
        al=min(stepfrac*step,1.)
        if late and dual<late:dZ=(1. if cent else 1.-sig)*rd1+dt*K-U(B.T@dy)
        else:dZ=sym(Ti@dz@Ti.T)
        X+=al*sym(T@dx@T.T);h+=al*dh;s+=al*ds
        y+=al*dy;Z+=al*dZ
        a+=al*da;w+=al*dw
        tau+=al*dt;kap+=al*dk
        if verbose>1:print('  step %.3f %.3f  sig %.1e'%(ap,al,sig),flush=True)
        if al<1.e-10 or min(s.min(),a.min(),y.min(),w.min(),tau,kap)<=0:break
    if out is None:raise RuntimeError('HSD failed')
    return out
