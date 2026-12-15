"""Exact Gram matrix, exterior control and Chebyshev coefficients."""
from fractions import Fraction as Q
from pathlib import Path
from math import isqrt,factorial,comb,lcm
from hashlib import sha256
import gzip,json,sys
from .pi import pi_bounds
if hasattr(sys,'get_int_max_str_digits') and 0<sys.get_int_max_str_digits()<10000:
    # Some exact monomial coefficients have a denominator of order 2048!.
    sys.set_int_max_str_digits(10000)
try:
    from gmpy2 import mpz as Z
except ImportError:
    Z=int

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def integer(x):
    return type(x) is int

def rational(x):
    require(type(x) is str or integer(x),'expected a rational, no floats')
    return Q(x)

def outer(d,tail):
    """Exact control outside the square, integral and constant."""
    cs,gs=d['x_scale'],d['g_scale']
    x,g=d['x'],d['g']
    require(integer(cs) and cs>0 and integer(gs) and gs>0,'bad scales')
    require(len(x)>1 and len(x)==len(g),'bad grid')
    require(all(integer(t) and t>0 for t in x) and all(a<b for a,b in zip(x,x[1:])),'bad x')
    require(all(integer(t) and t>=0 for t in g),'bad g')
    require(tail==rational(d['M0']) and Q(x[-1],cs)>=tail,'tail')
    require(min(t**3*b for t,b in zip(x,g))>=2*tail*x[0]**3*gs,'small x')
    integ=tail*Q(x[0]**2,2*cs**2)+Q(
        sum((b-a)*((2*a+b)*v+(a+2*b)*w) for a,b,v,w in zip(x,x[1:],g,g[1:])),6*cs**2*gs)
    require(integ==rational(d['J_over_2pi']),'integral')
    c=rational(d['C_upper'])
    piu=pi_bounds()[1]
    require(c**3>=Q(27,2)*piu*integ,'constant')

def gram(d,workers=1):
    """Sum w_i v_i v_i^T with one positive common denominator."""
    D=d['D']
    require(integer(D) and 0<=D<=2048 and rational(d['beta'])>0,'bad D or beta')
    require(len(d['v'])==len(d['w']),'factor count')
    if D==0:
        require(not d['v'],'expected the empty factorization')
        return [],Z(1),Q(1)
    # Absorb j! first.  The rational vectors exported from Laguerre
    # directions then have much smaller common denominators, especially
    # in high degree.  The algebra works for arbitrary rational vectors.
    facts=[factorial(i) for i in range(D)]
    rows=[]
    den=1
    for w,v in zip(d['w'],d['v']):
        a=rational(w)
        require(a>=0 and len(v)==D,'bad weight or factor length')
        row=[rational(a)*b for a,b in zip(v,facts)]
        scale=lcm(*(t.denominator for t in row))
        N=a.denominator*scale*scale
        den=lcm(den,N)
        rows.append((a.numerator,N,[Z(scale//t.denominator*t.numerator) for t in row]))
    terms=[(Z(w*(den//N)),row) for w,N,row in rows]
    M=[];tail=Z(0)
    for row,v in _map_rows(_gram_row,D,(D,terms),D,workers):
        M.append(row)
        tail+=v
    require(tail>=0,'negative trace')
    return M,Z(den),1+Q(int(tail),den<<(2*D+2))

def _gram_row(i,args):
    D,rows=args
    u=[Z(0)]*D
    for w,row in rows:
        v=w*row[i]
        if v:
            for j in range(i,D):
                u[j]+=v*row[j]
    # Include (i+j+3)!/(i! j!) here. All ratios are exact.
    fac=Z(comb(2*i,i)*(2*i+1)*(2*i+2)*(2*i+3))
    total=Z(0)
    for j in range(i,D):
        u[j]*=fac
        total+=u[j]<<(2*D-2-i-j+int(i!=j))
        fac=fac*(i+j+4)//(j+1)
    return u,total

def _parallel_row(index):
    return _job[0](index,_job[1])

def _map_rows(function,count,args,D,workers):
    # Parallelism changes neither formulas nor reduction order.
    import multiprocessing as mp
    if workers==1 or D<100 or 'fork' not in mp.get_all_start_methods():
        for i in range(count): yield function(i,args)
        return
    global _job
    _job=function,args
    try:
        with mp.get_context('fork').Pool(min(count,workers)) as pool:
            yield from pool.imap(_parallel_row,range(count),chunksize=2 if D<800 else 1)
    finally:
        del _job

def _trig_row(p,args):
    M,powers,T,D,L,P=args
    A=[Z(0)]*(p//2+1)
    for i in range(max(0,p-D-3),(p-4)//2+1):
        j=p-4-i
        b=M[i][j]
        if i==j:A[i+2]+=b
        else:
            for k,c in enumerate(powers[j-i]):
                A[i+2+k]+=b*c
    out=[Z(0)]*len(A)
    for q,a in enumerate(A):
        if a:
            v=a<<(4*(L-q)+P-p)
            for j,t in enumerate(T[q]):out[j]+=t*v
    return out

def _shift_row(j,args):
    # Compute the positive-degree coefficients of sum_p R[p,j] (1+z)^p
    # by Horner's rule in the polynomial ring over the integers.
    R,P=args
    row=[z[j] if len(z)>j else Z(0) for z in R]
    for t in range(P-1,-1,-1):
        for k in range(max(t,1),P):
            row[k]+=row[k+1]
    return row[1:]

def cheb(M,den,workers=1):
    """Return C, B with exact G=S sum C[j,k-1]/B T_j(1-2X) U_{k-1}(1-2Y)."""
    D=len(M)
    L=D+1
    P=2*L
    # A[p,q] multiplies (X/4)^q Im(Z^p). Off-diagonal powers combine
    # into r^s+(1-r)^s where r(1-r)=X/4.
    powers=[[Z(2)],[Z(1)]]
    for s in range(2,D):
        a=powers[-1]+[Z(0)]*(s//2+1-len(powers[-1]))
        for i,t in enumerate(powers[-2]):a[i+1]-=t
        powers.append(a)
    # (X/4)^q = 16^-q sum_j (2-delta_j0) (-1)^j binom(2q,q-j) T_j(1-2X)
    T=[]
    for q in range(L+1):
        v=Z(comb(2*q,q));t=[v]
        for j in range(1,q+1):
            v=-v*(q+1-j)//(q+j)
            t.append(2*v)
        T.append(t)
    R=list(_map_rows(_trig_row,P+1,(M,powers,T,D,L,P),D,workers))
    del T,powers
    # Z=(1+exp(i theta))/2. Im(Z^p) = S*sum_{k=1}^p 2^-p binom(p,k) U_{k-1}.
    C=list(_map_rows(_shift_row,L+1,(R,P),D,workers))
    return C,den<<(4*L+P)

def read_witness(path,workers=1):
    raw=Path(path).read_bytes()
    d=json.loads(gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw)
    M,den,tail=gram(d,workers)
    outer(d,tail)
    return d,M,den,{'certificate_sha256':sha256(raw).hexdigest(),'D':d['D'],
              'beta':str(Q(d['beta'])),'rank_terms':len(d['w']),'intervals':len(d['x'])-1,
              'J_over_2pi':d['J_over_2pi'],'C_upper':d['C_upper']}
