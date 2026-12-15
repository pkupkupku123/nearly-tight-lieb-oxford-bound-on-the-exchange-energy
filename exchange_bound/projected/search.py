"""Search over positive semidefinite matrices in a smooth Laguerre subspace."""
import json
import math
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from numba import set_num_threads
from threadpoolctl import threadpool_limits

from . import panels
from .solver import hsd, sym, val

class Discrete:
    def __init__(self,x,c,beta,P):
        self.x=x;self.c=c;self.beta=beta;self.P=P
        self.n=len(x);self.r=P.shape[1];self.p=self.r*(self.r+1)//2
        self.i,self.j=np.triu_indices(len(x))
        self.a,self.b=x[self.i],x[self.j]
        self.factor=2*self.a**3/self.b
        self.z2=(self.a/self.b)**4
        self.rhs=self.factor*(1-self.a-self.b)
        self.full=None

def dilation(D,k=1):
    T=np.eye(D)
    for a in range(k):
        n=D+a
        t=np.arange(1,n+1)
        v=.5*np.sqrt(t*(t+3))
        Y=np.zeros((n+1,D))
        Y[1:]=v[:,None]*T
        Y[:n-1]-=v[:-1,None]*T[1:]
        T=Y
    return T

def moment_jacobi(n):
    t=np.arange(1,n)
    z=-.5*np.sqrt(t*(t+3.))
    return np.diag(np.arange(2,n+2.))+np.diag(z,1)+np.diag(z,-1)

def radial(P,b,cut=23.,ex=.64,maxfactor=80.,minfactor=.2):
    d,r=P.shape
    t,A=la.eigh(moment_jacobi(d),driver='evd')
    Q=A.T@P
    F=(1.+(b*t/cut)**2)**(-ex)
    G=Q.T@(F[:,None]*Q)
    s,V=la.eigh(G,driver='evd')
    val=np.clip(1./np.sqrt(s),minfactor,maxfactor)
    print('conditioning',np.round(np.quantile(val,[0,.25,.5,.75,1]),4),flush=True)
    return (P@V)*val

def derivative(n):
    """Ordinary derivative of exp(-t) times the normalized Laguerre polynomial.
    The common t^2 factor is removed before differentiation and restored afterwards.
    """
    z=np.arange(1,n+1,dtype=float)
    s=np.sqrt(z*(z+1.)*(z+2.))
    T=np.triu(-2.*s[:,None]/s[None,:],k=1)
    T.flat[::n+1]=-1.
    return T

def modes(d, r, b):
    """Use the smoothest modes of the two third-derivative penalties."""
    low, corner, power = (12., 119., 1.34) if b == 6 else (9., 113., 1.24)
    t, U = la.eigh(moment_jacobi(d+3), driver='evd')
    freq = 1.+np.maximum(t,0.)*b/corner
    T = freq[:,None]**power*(U.T@dilation(d,3))
    A = np.linalg.matrix_power(derivative(d)*(low/b),3)
    _, _, v = la.svd(np.vstack([T,A]), full_matrices=False)
    return v[::-1][:r].T.copy()


def grid_problem(d,b,P,n,start,shape,ext,tails,turn=.17,lo=1.1e-5,head=1.565,
         damp=.78,slope=2.35):
    # Smooth change of the integration variable. A small logarithmic tail
    # is needed for kernels whose second contact branch extends past 1.565.
    def w(t):
        x=np.exp(t)
        z=(x/start)**3
        v=(x/turn)**2
        return (shape*t+(1.-shape)*np.log1p(z)/3.-damp*np.log1p(v)/2.+slope*x,
                shape+(1.-shape)*z/(1.+z)-damp*v/(1.+v)+slope*x)
    targets=np.linspace(w(np.log(lo))[0],w(np.log(head))[0],n)
    t=np.linspace(np.log(lo),np.log(head),n)
    for _ in range(24):
        v,grad=w(t);t+=np.clip((targets-v)/grad,-1,1)
    assert abs(w(t)[0]-targets).max()<1.e-10
    c=(targets[1]-targets[0])/w(t)[1];c[[0,-1]]*=.5
    if tails and ext>head:
        q=np.linspace(0.,1.,tails+1)
        f=(np.log(ext)-np.log(head))*(.55*q+.45*q*q)
        t=np.r_[t,t[-1]+f[1:]]
        c[-1]+=.5*f[1]
        c=np.r_[c,.5*(f[2:]-f[:-2]),.5*(f[-1]-f[-2])]
    return Discrete(np.exp(t),c,b,P)

def geographic(pr,kind=1,diag=3):
    """Denser in the bulk. A coarser net across the rest of the quadrant."""
    i,j=pr.i,pr.j
    a,v=pr.a,pr.b
    def zone(a0,y0,t,step,z0=0.):
        return (a>=a0)&(v>=y0)&(a+v<=t)&(i%step==0)&(j%step==0)&(a>=v*z0)
    keep=j-i<diag
    if kind==0:keep[:]=True
    elif kind==1:
        keep|=zone(.058,.13,1.19,1,.095)
        keep|=zone(.012,.032,1.45,2)
        keep|=zone(.002,.012,1.88,4)
        keep|=zone(0.,0.,9.,7)
    elif kind==2:
        keep|=zone(.046,.09,1.24,1,.046)
        keep|=zone(.011,.025,1.56,2)
        keep|=zone(.002,.009,2.1,3)
        keep|=zone(0.,0.,9.,6)
    elif kind==3:
        keep|=zone(.083,.149,1.15,1,.115)
        keep|=zone(.017,.044,1.34,2,.025)
        keep|=zone(.003,.018,1.77,4)
        keep|=zone(0.,0.,9.,8)
    elif kind==4:
        keep|=zone(.045,.10,1.21,2,.037)
        keep|=zone(.009,.022,1.54,3)
        keep|=zone(.001,.01,1.95,5)
        keep|=zone(0.,0.,9.,8)
    elif kind in (5,6,7):
        # A possible second branch near the diagonal at small arguments
        # is invisible on a mesh restricted to the bulk alone.
        radius={5:.28,6:.375,7:.5}[kind]
        keep|=zone(0.,0.,1.12,1,radius)
        keep|=zone(.045,.072,1.26,1,.067)
        keep|=zone(.003,.008,1.81,2 if kind!=7 else 3)
        keep|=zone(0.,0.,9.,6)
        keep|=(v>1.4)&(a>.018)&(a<.58)&(i%4==0)
    else:raise ValueError('mask')
    # Every tail variable must see at least a few moderately small arguments.
    keep|=(v>1.455)&(a>.029)&(a<.52)&(i%5==0)
    return np.flatnonzero(keep)

class Work:
    def __init__(self,pr,B,ids,thresholds=None,limits=None,drop=None,kind=1,
                 scaling=.56,early=3,interior=.17,period=4,targets=1,ycap=1.,crit=1.25e-10):
        self.pr=pr;self.B=B;self.ids=ids;self.n=pr.n
        self.steps=list(thresholds if thresholds is not None else
                 [7.e-5,4.e-6,4.e-7,2.8e-8,2.1e-9,1.7e-10])
        self.limits=list(limits if limits is not None else [.145,.215,.19,.12,.07,.05])
        self.steps+=[0.]*targets
        self.drop=drop or {}
        self.mul=(pr.factor+2.e-7)**scaling
        self.early=early;self.interior=interior;self.period=period
        self.k=0;self.last=-1;self.ycap=ycap;self.crit=crit
    def active(self):
        ids=self.ids;n=self.n;m=len(ids);pr=self.pr
        H=sp.coo_matrix((np.r_[pr.z2[ids],np.ones(m)],(np.tile(np.arange(m),2),
                 np.r_[pr.i[ids],pr.j[ids]])),shape=(m,n)).tocsr()
        return self.B[ids],H,pr.rhs[ids]
    def test(self,it,gap,err,tol):
        if self.k>=len(self.steps):return False
        if gap<=self.steps[self.k] and it>=self.last+self.period:
            self.last=it
            return True
        if err<tol:
            self.last=it
            return True
        return False
    def adapt(self,x,h,y,s,gap,err):
        k=self.k;self.k+=1
        pr=self.pr;j=pr.j;i=pr.i
        v=pr.rhs-self.B@x-pr.z2*h[i]-h[j]
        old=self.ids
        top=-np.inf
        v[old]=top
        worst=v.max()
        if not np.isfinite(worst):return None
        # The regularization on early barriers keeps unimportant rows away
        # from the limiting support. Add a neighborhood of nearly active rows.
        mu=max(1.e-23,gap/(len(old)+self.n+pr.r+1))
        expand=k<self.early
        budget=max(1,int(self.limits[min(k,len(self.limits)-1)]*len(old)))
        bound=max(self.crit,min(1.e-8,gap*.065))
        if not expand and worst<=bound:
            print('no additions',k,worst,gap,flush=True)
            return None
        worth=v/self.mul
        valid=np.ones_like(i,dtype=bool)
        valid[old]=False
        if expand:valid&=v>=-35.*np.sqrt(mu)*self.mul
        else:valid&=v>bound*.03
        def highest(score,num):
            if num<1:return np.empty(0,dtype=int)
            good=np.flatnonzero(valid)
            if len(good)<=num:return good
            return good[np.argpartition(score[good],-num)[-num:]]
        # Include the largest violation at each endpoint and then by score.
        best=np.full(pr.n,bound)
        np.maximum.at(best,j,v)
        cap=np.flatnonzero((v>=best[j])&(v>bound))
        head=highest(v,min(budget//3,np.count_nonzero(v>=bound)))
        idx=np.union1d(head,cap)
        valid[idx]=False
        ins=np.union1d(idx,highest(worth,budget-len(idx)))
        if not len(ins):return None
        retain=np.ones(len(old),bool)
        if str(k) in self.drop:
            # Limit the total discarded dual charge separately at each node.
            # This is used only in floating search, never in a bound.
            keep=float(self.drop[str(k)])
            quality=y*(self.mul[old]+.0002)**.65
            cut=np.partition(quality,int((1.-keep)*len(old)))[int((1.-keep)*len(old))]
            retain=(quality>=cut)|(s<4.e-11)|(j[old]-i[old]<2)|(y>1.e-6)
        ids=np.union1d(old[retain],ins)
        y1=np.empty(len(ids));s1=np.empty(len(ids))
        home=np.searchsorted(ids,old[retain]);fresh=np.searchsorted(ids,ins)
        s1[home]=s[retain];y1[home]=y[retain]
        s1[fresh]=np.maximum(-v[ins],self.interior*np.sqrt(mu))
        y1[fresh]=np.minimum(mu/s1[fresh],self.ycap*gap) if self.ycap else mu/s1[fresh]
        print('adjust',k,'gap',gap,'old',len(old),'new',len(ids),'add',len(ins),'max omitted',worst,
             'count',np.sum(v>bound),'charge',y1[fresh].sum(),'drop',y[~retain].sum(),flush=True)
        self.ids=ids
        return (*self.active(),y1,s1)

def norms(n,alpha=3):
    a=np.ones(n)
    for j in range(1,alpha+1):a*=np.arange(n)+j
    return np.sqrt(a/2**(1+alpha))

def factors(M,beta,digits=22,thr=1.e-13):
    """Round the Laguerre directions before converting to rational monomials."""
    d=len(M)
    eig,p=la.eigh((M+M.T)*.5,driver='evd')
    scale=10**digits
    B=norms(d,3)
    M0=Q(1)
    Mt=np.zeros_like(M);W=[];V=[]
    # Column j of the integer Laguerre change of basis.
    tab=[]
    for j in range(d):
        q=[1]
        for k in range(j+1,d):
            q.append(q[-1]*(k+3)//(k-j))
        tab.append(q)
    den=[scale*math.factorial(j) for j in range(d)]
    for a,v in zip(eig[::-1],p.T[::-1]):
        if a<thr: continue
        w=Q(format(a,'.17g'))
        u=[round(float(t)*scale) for t in v/B]
        row=[str(Q((-2)**j*sum(x*y for x,y in zip(tab[j],u[j:])),den[j])) for j in range(d)]
        # Laguerre orthogonality at alpha=3
        M0+=w*Q(sum((k+1)*(k+2)*(k+3)*n*n for k,n in enumerate(u)),16*scale**2)
        W.append(str(w));V.append(row)
        vf=np.array(u,float)/float(scale)*B
        Mt+=float(w)*np.outer(vf,vf)
    assert abs(float(M0)-1.-np.trace(Mt))<1e-8
    return dict(D=d,beta=str(Q(str(beta)).limit_denominator(10**6)),w=W,v=V,M0=str(M0))

def solve(d, b, r, n, rounds):
    """Solve the projected SDP and return a numerical candidate only."""
    P = modes(d,r,b)
    # Parameters for the two scales in Table I.
    if b == 6:
        kind, ext, tails, e = 6, 3.18, 58, 2.25e-13
        stages = dict(early=1, ycap=.75, crit=9e-11, interior=.19,
                      thresholds=[.00011,4e-6,2.8e-7,1.6e-8,1.7e-9,1.5e-10],
                      limits=[.165,.14,.12,.065,.05,.03])
        cap, chunk, threshold = 115, 81, 1.8e-12
    else:
        kind, ext, tails, e = 2, 3.18, 58, 4.8e-13
        stages = dict(early=2, ycap=.46, crit=1.2e-10, interior=.142,
                      thresholds=[.000135,9e-6,9e-7,7e-8,3.5e-9,2e-10],
                      limits=[.245,.25,.16,.09,.05,.05])
        cap, chunk, threshold = 112, 73, 1.1e-12
    pr = grid_problem(d,b,P,n,min(.035,3.3/(d*b)),.105,ext,tails,
                      lo=4e-6,damp=.8,slope=2.85)
    ids = geographic(pr,kind)
    R = dilation(d,3)@P/19**3
    K = e*(np.eye(r)+R.T@R)
    F = radial(P,b,cut=21.,ex=.56,maxfactor=85.)
    T = P.T@F
    G = sym(T.T@K@T)
    A = panels.block(pr.x,pr.i,pr.j,b,F,step=.54,cap=cap,chunk=chunk)
    A *= -pr.factor[:,None]
    work = Work(pr,A,ids,**stages)
    X,h,*_ = hsd(*work.active(),pr.c,G,0.,x0=.066,tol=8.1e-11,maxiter=rounds,
                 qr=6.e-8,late=1.,work=work)
    M = sym(F@X@F.T)
    doc = factors(M,b,thr=threshold)
    doc.update(status='NUMERICAL_CANDIDATE', x=pr.x.tolist(), g=(h/pr.x**2).tolist(),
               C_grid=float(val(pr.c@h)))
    return doc


def optimize(D, beta, rank, grid, rounds, workers, output, warm_start=None, seed=7102):
    if warm_start is not None or seed != 7102:
        raise ValueError('Warm starts and random seeds apply to column generation only')
    if not (2 <= rank <= D and grid >= 20 and rounds > 0 and workers >= 1):
        raise ValueError('Require 2 <= rank <= D, grid >= 20 and positive rounds and workers')
    set_num_threads(workers)
    with threadpool_limits(limits=workers):
        candidate = solve(D,beta,rank,grid,rounds)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(candidate,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=candidate['status'],D=D,beta=beta,C_grid=candidate['C_grid'])))
    return candidate
