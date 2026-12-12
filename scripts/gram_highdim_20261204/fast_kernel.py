"""Compiled floating discovery evaluator; never used for proof acceptance."""
import numpy as np
from numba import njit,prange

@njit(parallel=True,cache=True)
def evaluate(a,b,beta,matrix):
    q=len(matrix);out=np.empty(len(a))
    for k in prange(len(a)):
        x=beta*a[k];y=beta*b[k];xy=x*y;s=x+y;den=s-1j*xy
        u=(y-x+1j*xy)/den;v=(x-y+1j*xy)/den;w=(-s-1j*xy)/den
        fac=6*(xy/(s*s))**2*(1-1j*xy/s)**(-4)
        previous=np.zeros(q,np.complex128);prefix_prev=np.zeros(q,np.complex128)
        current=np.empty(q,np.complex128);prefix=np.empty(q,np.complex128)
        result=0.;compensation=0.
        for m in range(q):
            for n in range(q):
                if m==0:
                    z=1.+0j if n==0 else -(n+3.)/n*v*current[n-1]
                elif n==0:z=-(m+3.)/m*u*previous[n]
                else:z=-(m+3.)/m*(u*previous[n]+w*previous[n-1])-v*current[n-1]
                current[n]=z
                pre=z+prefix_prev[n]
                if n:pre+=prefix[n-1]-prefix_prev[n-1]
                prefix[n]=pre
                value=matrix[m,n]*(fac*pre).imag
                inc=value-compensation;tmp=result+inc;compensation=(tmp-result)-inc;result=tmp
            previous,current=current,previous;prefix_prev,prefix=prefix,prefix_prev
        out[k]=result
    return out
