"""Exact certificate for the analytic LLS control, using integer/rational arithmetic.

The continuum feasibility argument is in notes/simple_gram_20261201/hand_bound.tex.
This program checks its polynomial identities and a two-sided integral enclosure.
No floating arithmetic participates in acceptance.
"""
import argparse,json,math,hashlib
from fractions import Fraction as Q
from pathlib import Path

def add(a,b):
    return [(a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b)))]
def mul(a,b):
    r=[Q(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):r[i+j]+=x*y
    return r
def sc(a,s):return [x*s for x in a]
def pw(a,n):
    r=[Q(1)]
    for _ in range(n):r=mul(r,a)
    return r
def der(a):return [i*a[i] for i in range(1,len(a))]
def same(a,b):assert not any(add(a,sc(b,-1)))
def val(a,x):
    y=Q(0)
    for c in reversed(a):y=y*x+c
    return y
def ceiling(q):return -((-q.numerator)//q.denominator)
def atan_bounds(q,n=32):
    s=sum((Q((-1)**k,(2*k+1)*q**(2*k+1)) for k in range(n)),Q(0))
    t=s+Q((-1)**n,(2*n+1)*q**(2*n+1))
    return min(s,t),max(s,t)
def pi_bounds():
    a,b=atan_bounds(5);c,d=atan_bounds(239)
    return 16*a-4*d,16*b-4*c
def decimal_cube_bounds(lo,hi,places=13):
    scale=10**places
    def floor_root(q):
        low,high=0,2*scale
        while high-low>1:
            mid=(high+low)//2
            if Q(mid,scale)**3<=q:low=mid
            else:high=mid
        return low
    return Q(floor_root(lo),scale),Q(floor_root(hi)+1,scale)

def verify(n=16384):
    assert __debug__ and n>0
    U=[1,1,1];V=[3,7,7,7];F=[11,11,8]
    P=[761,1825,2940,-7560,-19950,-10290,49980,88200,66885,18865,2744]
    # Fourth derivative of F/V.
    N=F
    for k in range(1,5):N=add(mul(der(N),V),sc(mul(N,der(V)),-k))
    same(N,sc(P,168))
    # Explicit nonnegative polynomial identity on [0,1].
    B=[Q(761),Q(1887,2),Q(3574,3),Q(2883,2),Q(1536),Q(1181),0,0,0,Q(44064),Q(194400)]
    positive=[0]
    for k,c in enumerate(B):positive=add(positive,sc(mul([0]*k+[1],pw([1,-1],10-k)),c*math.comb(10,k)))
    positive=add(positive,sc(mul(mul([0]*6+[1],pw([1,-1],2)),add(sc(pw([7,-15],2),2),[0,0,691])),Q(2160,7)))
    same(P,positive)
    # Integral identity A = 135/392 - 27/196 integral(F/V).
    hp=add(mul([468,0,0,-252],pw(V,2)),sc(add(mul([1,14],V),sc(mul([4,1,7],der(V)),-1)),-81))
    same(add(sc(hp,Q(1,1372)),sc(mul(F,V),-Q(27,196))),sc(mul([0,0,1,-1],pw(U,3)),9))
    fp=lambda x:(val(der(F),x)*val(V,x)-val(F,x)*val(der(V),x))/val(V,x)**2
    delta=fp(Q(1))-fp(Q(0));assert delta==Q(551,144)
    # Enclose trapezoid values individually on a fixed rational lattice.
    unit=10**40;low=high=0
    for i in range(n+1):
        x=Q(i,n);y=val(F,x)/val(V,x)*unit;w=1 if i in (0,n) else 2
        low+=w*(y.numerator//y.denominator);high+=w*ceiling(y)
    jl=Q(low,2*n*unit)-delta/(12*n*n)
    # Peano kernel integral is d^5/720 per cell.
    fourth_bound=Q(168*sum(abs(c) for c in P),3**5)
    ju=Q(high,2*n*unit)-delta/(12*n*n)+fourth_bound/(720*n**4)
    al=Q(135,392)-Q(27,196)*ju;au=Q(135,392)-Q(27,196)*jl
    pl,pu=pi_bounds();cl,cu=decimal_cube_bounds(Q(27,2)*pl*al,Q(27,2)*pu*au)
    assert cu**3>Q(27,2)*pu*au and cl**3<=Q(27,2)*pl*al
    return dict(status='PASS_EXACT_ANALYTIC_CONTROL_CERTIFICATE',D=[0,1],kernel='zero',
                n=n,integral_lower=str(al),integral_upper=str(au),pi_lower=str(pl),pi_upper=str(pu),
                constant_lower=str(cl),claimed_constant=str(cu),constant_upper_decimal=float(cu),
                note='Lower endpoint bounds this explicit control only, not the variational optimum.',
                source='https://arxiv.org/html/2203.12473v3#S3',
                verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--n',type=int,default=16384);a=p.parse_args()
    report=verify(a.n);Path(a.output).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
