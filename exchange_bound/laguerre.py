"""Stable Laguerre evaluation and exact conversion to the paper's monomial basis."""
import math
from fractions import Fraction as Q
import numpy as np
def lag_norm(n):
    return math.sqrt((n+1)*(n+2)*(n+3)*(n+4)/32)

def rational_raw_vector(v):
    """Round in the well-conditioned Laguerre basis, then transform exactly."""
    lag=[Q(format(float(z)/lag_norm(n),'.17g')) for n,z in enumerate(v)]
    raw=[sum((lag[n]*Q((-2)**j*math.comb(n+4,n-j),math.factorial(j))
        for n in range(j,len(v))),Q(0)) for j in range(len(v))]
    return [str(z) for z in raw]

def gram_columns_laguerre(a,b,beta,degree):
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float));a=a.ravel();b=b.ravel()
    x,y=beta*a,beta*b;xy=x*y;s=x+y;den=s-1j*xy
    u=(y-x+1j*xy)/den;v=(x-y+1j*xy)/den;w=(-s-1j*xy)/den
    fac=6*(xy/s**2)**2*(1-1j*xy/s)**(-4)
    q=degree+1;pairs=list(zip(*np.triu_indices(q)));index={p:k for k,p in enumerate(pairs)}
    out=np.zeros((len(a),len(pairs)))
    previous=np.zeros((q,len(a)),complex);prefix_prev=np.zeros_like(previous)
    for m in range(q):
        current=np.zeros_like(previous);prefix=np.zeros_like(previous)
        for n in range(q):
            if m==0:
                current[n]=np.ones(len(a)) if n==0 else -(n+3)/n*v*current[n-1]
            elif n==0:current[n]=-(m+3)/m*u*previous[n]
            else:current[n]=-(m+3)/m*(u*previous[n]+w*previous[n-1])-v*current[n-1]
            prefix[n]=current[n]+prefix_prev[n]
            if n:prefix[n]+=prefix[n-1]-prefix_prev[n-1]
            value=(fac*prefix[n]).imag/(lag_norm(m)*lag_norm(n))
            out[:,index[(min(m,n),max(m,n))]]+=(1 if m==n else .5)*value
        previous,prefix_prev=current,prefix
    return out,pairs

def evaluate_laguerre(a,b,beta,matrix,normalized=False):
    """Evaluate fixed sum_ij M_ij G_ij without allocating a Gram tensor.

    By default matrix uses UNNORMALIZED Laguerre coordinates; if built from
    rational c_n=round(v_n/norm_n), this matches the rational exported witness.
    This function is a discovery evaluator, not an interval certificate.
    """
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float));shape=a.shape;a=a.ravel();b=b.ravel()
    x,y=beta*a,beta*b;xy=x*y;s=x+y;den=s-1j*xy
    u=(y-x+1j*xy)/den;v=(x-y+1j*xy)/den;w=(-s-1j*xy)/den
    fac=6*(xy/s**2)**2*(1-1j*xy/s)**(-4)
    matrix=np.asarray(matrix,float);q=len(matrix)
    previous=np.zeros((q,len(a)),complex);prefix_prev=np.zeros_like(previous)
    out=np.zeros(len(a));compensation=np.zeros(len(a))
    for m in range(q):
        current=np.zeros_like(previous);prefix=np.zeros_like(previous)
        for n in range(q):
            if m==0:current[n]=np.ones(len(a)) if n==0 else -(n+3)/n*v*current[n-1]
            elif n==0:current[n]=-(m+3)/m*u*previous[n]
            else:current[n]=-(m+3)/m*(u*previous[n]+w*previous[n-1])-v*current[n-1]
            prefix[n]=current[n]+prefix_prev[n]
            if n:prefix[n]+=prefix[n-1]-prefix_prev[n-1]
            value=matrix[m,n]*(fac*prefix[n]).imag
            if normalized:value/=lag_norm(m)*lag_norm(n)
            increment=value-compensation;tmp=out+increment;compensation=(tmp-out)-increment;out=tmp
        previous,prefix_prev=current,prefix
    return out.reshape(shape)

def laguerre_coefficients(raw):
    """Invert the triangular polynomial transform using exact rationals."""
    coefficients = [Q(z) for z in raw]
    lag = [Q(0)] * len(raw)
    for j in reversed(range(len(raw))):
        remainder = sum((lag[n] * Q((-2)**j * math.comb(n+4,n-j), math.factorial(j))
                         for n in range(j+1,len(raw))), Q(0))
        lag[j] = (coefficients[j] - remainder) / Q((-2)**j, math.factorial(j))
    return lag

def laguerre_vector(raw):
    return np.array([float(z)*lag_norm(n) for n,z in enumerate(laguerre_coefficients(raw))])
