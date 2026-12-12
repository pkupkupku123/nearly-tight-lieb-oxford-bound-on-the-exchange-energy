"""Exact interval acceleration: sign-aware products and one rounding per dot sum.

For nonnegative t-power interval [l,h] and coefficient interval [c,d],
the product lower endpoint is c*l if c>=0 else c*h, and its upper
endpoint is d*h if d>=0 else d*l. Accumulate these integer products
exactly before outward division by S. No floating arithmetic is involved.
"""
import hashlib
from functools import lru_cache
from pathlib import Path
import gmpy2 as g
import gmp_backend as base
import fast_moments
S=g.mpz(10)**220
ORIGINAL_IMUL=base.arithmetic.imul
ORIGINAL_POINT=base.kernel.kernel_data
CURRENT_TERMS=None;CURRENT_BETA=None;POINT_TERMS=None

def imul(x,y):
    a,b=x;c,d=y
    if a>=0:
        if c>=0:lo,hi=a*c,b*d
        elif d<=0:lo,hi=b*c,a*d
        else:lo,hi=b*c,b*d
    elif b<=0:
        if c>=0:lo,hi=a*d,b*c
        elif d<=0:lo,hi=b*d,a*c
        else:lo,hi=a*d,a*c
    else:
        if c>=0:lo,hi=a*d,b*d
        elif d<=0:lo,hi=b*c,a*c
        else:lo,hi=min(a*d,b*c),max(a*c,b*d)
    return g.f_div(lo,S),g.c_div(hi,S)

def dot(powers,entries,index,shift):
    low=g.mpz(0);high=g.mpz(0)
    for row in entries:
        k=row[0];c,d=row[index];a,b=powers[k-shift]
        low+=c*(a if c>=0 else b)
        high+=d*(b if d>=0 else a)
    return g.f_div(low,S),g.c_div(high,S)

@lru_cache(maxsize=32768)
def point(t,u):
    assert t>=0
    beta=CURRENT_BETA;pp=POINT_TERMS
    z=beta*u;zr,zs=z.numerator,z.denominator;den=zs*zs+zr*zr
    v=((g.f_div(S*zs*zs,den),g.c_div(S*zs*zs,den)),(g.f_div(S*zs*zr,den),g.c_div(S*zs*zr,den)))
    vp=[((S,S),(0,0))]
    for _ in range(max(p for p,*_ in pp)+2):vp.append(base.arithmetic.cmul(vp[-1],v))
    T=base.kernel.iv(t);powers=[(S,S)]
    for _ in range(max(k for _,entries,*_ in pp for k,*_ in entries)):powers.append(imul(powers[-1],T))
    value=gt=gu=gtt=gtu=guu=(0,0);add=base.arithmetic.iadd
    for p,entries,pb,ppbb in pp:
        pol=dot(powers,entries,1,0);dp=dot(powers,entries,2,1);ddp=dot(powers,entries,3,2)
        fu=imul(vp[p+1][0],pb);fuu=imul(vp[p+2][1],ppbb)
        value=add(value,imul(pol,vp[p][1]));gt=add(gt,imul(dp,vp[p][1]));gu=add(gu,imul(pol,fu))
        gtt=add(gtt,imul(ddp,vp[p][1]));gtu=add(gtu,imul(dp,fu));guu=add(guu,imul(pol,fuu))
    return value,gt,gu,gtt,gtu,guu,0,0

def kernel_data(t,u,tl,tu,ul,beta,terms,only_point=False):
    global CURRENT_TERMS,CURRENT_BETA,POINT_TERMS
    if not only_point:return ORIGINAL_POINT(t,u,tl,tu,ul,beta,terms,only_point)
    if not terms:return ((0,0),)*6+(0,0)
    if terms is not CURRENT_TERMS or beta!=CURRENT_BETA:
        CURRENT_TERMS=terms;CURRENT_BETA=beta
        POINT_TERMS=base.kernel.prepared_point_terms(beta,tuple(terms));point.cache_clear()
    return point(t,u)

def enable():
    meta=base.enable()
    for module in (base.arithmetic,base.kernel,base.affine):module.imul=imul
    base.kernel.kernel_data=kernel_data;base.affine.kernel_data=kernel_data
    base.affine.moments_through_three=fast_moments.moments
    meta.update(interval_sum='Exact integer dot sums before outward division; positive-power endpoint products.',
                fast_backend_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                fast_moments_sha256=hashlib.sha256(Path(fast_moments.__file__).read_bytes()).hexdigest())
    return meta
