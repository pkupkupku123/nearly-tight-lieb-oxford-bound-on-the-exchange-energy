"""Adaptive control meshes and numerical padding before exact verification."""
import json
import math
import os
import subprocess
import tempfile
import time
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import scipy.fft as fft
from numba import njit, prange, set_num_threads
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from ..exact.certify import assemble, tile_input
from ..exact.exact_input import gram, cheb
from ..exact.pi import ceiling, pi_bounds
from ..witness import load, save
from .cursor import rows
from .solver import val

CS = 10**14
GS = 10**34
NPOINTS=18
OFF=NPOINTS//2
def fine(c,fac=10):
    a=fft.next_fast_len((len(c)-1)*fac)
    b=fft.next_fast_len(c.shape[1]*fac)
    u=c.copy()
    u[1:]*=.5
    z=fft.dct(u,n=a+1,axis=0,type=1)
    w=fft.dst(z,n=b-1,axis=1,type=1)*.5
    zz=np.pad(w,((0,0),(1,1)))
    A=np.pad(zz,((OFF,OFF),(OFF,OFF)),mode='reflect')
    A[:,:OFF]*=-1;A[:,-OFF:]*=-1
    return A
den=np.array([(-1)**(NPOINTS-1-j)/(math.factorial(j)*math.factorial(NPOINTS-j-1)) for j in range(NPOINTS)])
@njit(inline='always',fastmath=True)
def lc(s,w):
    a=math.floor(s)
    t=s-a+OFF-1
    z=1.
    for j in range(NPOINTS):
        w[j]=z
        z*=t-j
    z=1.
    for j in range(NPOINTS-1,-1,-1):
        w[j]*=z*den[j]
        z*=t-j
    return a+1
@njit(cache=True,fastmath=True,parallel=True)
def coarse(x,y,beta,A):
    # 0 < x <= y
    ax=(A.shape[0]-2*OFF-1)/np.pi*4
    by=(A.shape[1]-2*OFF-1)/np.pi*2
    vals=np.empty(len(x))
    for k in prange(len(x)):
        xx=x[k];yy=y[k]
        z=xx/yy
        wx=np.empty(NPOINTS);wy=np.empty(NPOINTS)
        ix=lc(ax*math.atan(math.sqrt(z)),wx)
        iy=lc(by*math.atan(beta*xx/(1.+z)),wy)
        c=0.
        for i in range(NPOINTS):
            f=0.
            for j in range(NPOINTS):
                f+=A[ix+i,iy+j]*wy[j]
            c+=wx[i]*f
        vals[k]=c
    return vals

def root(v,places=12):
    a,b=0,2*10**places
    while Q(b,10**places)**3<v:b*=2
    while b-a>1:
        m=(a+b)//2
        if Q(m,10**places)**3<v:a=m
        else:b=m
    return Q(b,10**places)


def cost(x):
    w=np.diff(x)
    return (np.r_[w*(2*x[:-1]+x[1:])/6,0.]+np.r_[0.,w*(x[:-1]+2*x[1:])/6])/(x*x)

def discretize(t,rho,n,limit,step=92,cs=None):
    if cs is None:cs=CS
    u=np.r_[0.,np.cumsum(.5*np.diff(t)*(rho[1:]+rho[:-1]))]
    x=np.interp(np.linspace(0,u[-1],n),u,t)
    a=np.exp(x)
    R=2**math.ceil(math.log2(max(2.,float(limit))))
    nodes=np.r_[a[0]*1.06,a,np.geomspace(a[-1],R,step)]
    return np.unique(np.rint(nodes*cs).astype('i8'))

def base_nodes(d,b,n,limit,delta):
    t=np.linspace(np.log(delta),np.log(1.57),5000)
    x=np.exp(t)
    corner=min(.125,1.6/(d*b))
    rho=.025+x**2/(x**2+corner**2) - .56*x/(x+.18)+3.4*x
    return discretize(t,np.maximum(rho,.034),n,limit)

def curv(x,g):
    dx=np.diff(x)
    d2=2*np.diff(np.diff(g)/dx)/(dx[1:]+dx[:-1])
    return np.r_[d2[0],d2,d2[-1]]

def adapt(x,g,limit,n,d,b,sharp=.92):
    # Piecewise linear g. A local error |g''| dx^2 is integrated against
    # x dx, so use a node density proportional to (x^4 |g''|)^(1/3) in log x.
    d2=curv(x,g)
    t=np.log(x)
    end=np.searchsorted(x,1.57-1.e-10)+1
    corner=min(.09,1./(b*d))
    rho=np.cbrt(abs(x**4*d2))
    r=maximum_filter1d(rho,size=5)
    scale=np.quantile(r[:end],.8)+1.e-9
    density=gaussian_filter1d(np.minimum(r,8*scale),3)
    floor=.015+.19*x*x/(x*x+corner**2)+.42*x
    density=density*sharp+scale*floor*(1.4-sharp)
    return discretize(t[:end],density[:end],n,limit,step=144)

def plan(x0,h0,x):
    t=np.log(x0)
    hh=np.interp(np.log(x),t,h0)
    e=abs(np.diff(h0,2))
    scale=maximum_filter1d(np.r_[e[0],e,e[-1]],size=9)
    H=np.interp(np.log(x),t,scale)
    return np.maximum(hh,0.),np.maximum(1.35*H,4.e-9)

def collect(x,b,T,start=None,chunk=240000,diagonly=False):
    n=len(x)
    ix=np.arange(n,dtype='i')
    diag=x*x*np.maximum(0.,1.-2*x+coarse(x,x,b,T))
    ii=[ix];jj=[ix];rr=[diag*2]
    if start is not None:
        h,err=plan(*start,x)
        h=np.maximum(diag,h)
    k=1
    while k<n:
        length=min(n-k,max(1,int(math.sqrt(k*k+2*chunk))-k))
        y=ix[k:k+length]
        start_at=y*(y.astype('i8')-1)//2
        j=np.repeat(y,y)
        i=(np.arange(len(j))-(j.astype('i8')*(j-1)//2-start_at[0])).astype('i')
        a=x[i];z=x[j]
        K=2*a**3/z*(1.-a-z+coarse(a,z,b,T))
        w=(a/z)**4
        use=(K>diag[j]+w*diag[i]+1.e-14)
        if start is not None:
            # Ignore apparently loose rows to save memory. Every continuous
            # pair, including these, will be visited in the separate proof.
            cond=K-w*h[i]
            peak=np.maximum(diag[y],np.maximum.reduceat(cond,start_at-start_at[0]))
            use&=(cond+w*err[i]+err[j]>=peak[j-k])
        ii.append(i[use]);jj.append(j[use]);rr.append(K[use])
        k+=length
    return tuple(map(np.concatenate,(ii,jj,rr)))

def node_lp(edges,b,T,start=None,verbose=0):
    t=time.time()
    x=edges/CS
    c=cost(x)
    ii,jj,r=collect(x,b,T,start)
    print('rows',len(x),len(ii),time.time()-t,flush=True)
    initial=None;lower=None
    if start is not None:
        approx=np.interp(x,start[0],start[1])
        _,err=plan(*start,x)
        lower=approx-.20*err
        gap=r-approx[jj]-(x[ii]/x[jj])**4*approx[ii]
        best=np.full(len(x),-np.inf)
        np.maximum.at(best,jj,gap)
        np.maximum.at(best,ii,gap)
        initial=(gap==best[ii])|(gap==best[jj])
    h=rows(x,c,ii,jj,r,initial=initial,verbose=verbose,lower=lower)
    print('LP',format(val(c@h),'.12f'),time.time()-t,flush=True)
    return x,h

def pad(x,g,d,coeff=.075,scale=1.):
    # Deliberately small. suggest.cpp will find points needing extra overhead.
    dx=np.diff(x)
    width=np.maximum(np.r_[dx[0],dx],np.r_[dx,dx[-1]])
    s=maximum_filter1d(np.maximum(0,-curv(x,g)),size=3)
    m=coeff*width**2*s
    add=scale*(.8e-10*g+1.25e-10+1.e-11/(x*x+.005**2))
    m+=add
    m[x>1.57]=0.
    return g+m

def beyond(edges,k):
    # Some early kernels have a shoulder in H just above the SDP grid.
    # Resolve it with short steps, then switch back to logarithmic cells.
    n=max(125,int(.053*k))
    y=np.linspace(0.,1.,n+1)
    v=1.57+.50*y+.93*y*y*y
    last=np.geomspace(v[-1],edges[-1]/CS,155)
    u=np.rint(np.r_[v,last]*CS).astype('i8')
    return np.unique(np.r_[edges[edges<=u[0]],u])

def objective(d):
    x,g = d['x'],d['g']
    cs,gs = d['x_scale'],d['g_scale']
    A = Q(d['M0'])*Q(x[0]**2,2*cs**2) + Q(
        sum((b-a)*((2*a+b)*v+(a+2*b)*w) for a,b,v,w in zip(x,x[1:],g,g[1:])),
        6*cs**2*gs)
    return str(A),str(root(Q(27,2)*pi_bounds()[1]*A))


def padding(doc, tiles, workers):
    """Estimate extra nodal margins. Only a separate verification can certify them."""
    _, data = assemble(doc,{},tiles)
    with tempfile.TemporaryDirectory(prefix='exchange-padding-') as tmp:
        exe = Path(tmp)/'suggest'
        cpp = Path(__file__).with_name('suggest.cpp')
        subprocess.run(['g++','-O3','-std=c++17','-fopenmp',str(cpp),'-o',str(exe)],check=True)
        proc = subprocess.run([str(exe),'3.6e-11','2.7e-10'],input=data,stdout=subprocess.PIPE,
                              env=dict(os.environ,OMP_NUM_THREADS=str(workers)),check=True)
    inc = [Q(v.decode())*Q(118,100) for v in proc.stdout.splitlines()]
    if len(inc) != len(doc['g']) or min(inc) < 0:
        raise ValueError('Invalid control padding')
    doc['g'] = [v+ceiling(t*GS) for v,t in zip(doc['g'],inc)]


def build(source, output, grid=5760, workers=1):
    """Keep the rational Gram factors and optimize a new piecewise linear control."""
    if grid < 200 or workers < 1:
        raise ValueError('Require grid >= 200 and a positive worker count')
    set_num_threads(workers)
    data = load(source)
    d = {k:data[k] for k in ('D','beta','w','v')}
    D = d['D']
    if D < 2 or Q(d['beta']) not in (4,6):
        raise ValueError('Adaptive construction requires D >= 2 and beta = 4 or 6')
    b = int(Q(d['beta']))
    M,den,mass = gram(d,workers)
    d['M0'] = str(mass)
    C,B = cheb(M,den,workers)
    del M
    # Numerical interpolation is used only in the finite control LP.
    table = fine(np.array([[float(t/B) for t in row] for row in C]),fac=7)
    L = float(mass)
    if CS*2**math.ceil(math.log2(max(2.,L))) >= 2**62:
        raise ValueError('Exterior endpoint exceeds the adaptive grid range')
    delta = min(1.6e-7,6.e-6/math.sqrt(L))
    sizes = [min(grid,max(1240,min(2750,1250+7*D)))]
    if grid > 12000:
        sizes.append(max(3200,int(math.sqrt(sizes[0]*grid))))
    if sizes[-1] != grid:
        sizes.append(grid)
    start = None
    for k in sizes:
        if start is None:
            edges = base_nodes(D,b,k,L,delta)
        else:
            edges = adapt(x,g,L,k,D,b,.952)
        if D >= 340 and L >= 4.:
            edges = beyond(edges,k)
        x,h = node_lp(edges,b,table,start)
        g = h/x**2
        start = x,h
    del table
    scale = .42 if b == 4 else .43
    g = pad(x,g,D,.048,scale)
    if D >= 340:
        g[(x>1.57)&(x<=3.)] += scale*4.e-11
    ticks = list(map(int,edges))
    values = [max(ceiling(Q(float(v))*GS),ceiling(2*mass*Q(ticks[0],t)**3*GS))
              for t,v in zip(ticks,g)]
    d.update(x_scale=CS,x=ticks,g_scale=GS,g=values)
    padding(d,tile_input(C,B,42),workers)
    d['J_over_2pi'],d['C_upper'] = objective(d)
    save(output,d)
    print(json.dumps(dict(status='BUILT_PENDING_CONTINUOUS_VERIFICATION',D=D,C_upper=d['C_upper'])))
    return d
