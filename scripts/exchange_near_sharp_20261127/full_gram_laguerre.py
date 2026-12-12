"""Normalized Laguerre Fourier Gram kernels via a bivariate generating function.

phi_n(q)=q exp(-q) L_n^4(2q), radial norm^2=(n+4)!/(32 n!).
No monomial transform is used in the floating kernel calculation.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import math,json,sys,time,argparse
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
import mpmath as mp
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,csr_matrix,hstack
from full_gram_search import encode_direction


def lag_norm(n):
    return math.sqrt((n+1)*(n+2)*(n+3)*(n+4)/32)


def monomial_transform(degree):
    out=np.zeros((degree+1,degree+1))
    for n in range(degree+1):
        for j in range(n+1):out[j,n]=(-2.)**j*math.comb(n+4,n-j)/math.factorial(j)/lag_norm(n)
    return out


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


def source_laguerre_matrix(source):
    """Rounded unnormalized coordinates matching rational_raw_vector exactly."""
    d=json.loads(Path(source).read_text()) if isinstance(source,(str,Path)) else source
    vectors=np.array([[float(Q(format(float(z)/lag_norm(n),'.17g')))
        for n,z in enumerate(row)] for row in d['directions_laguerre']])
    return (vectors.T*np.asarray(d['weights']))@vectors


def audit(degree=17,beta=4,points=30):
    from full_gram_search import cross_raw
    rng=np.random.default_rng(27);a,b=np.exp(rng.uniform(np.log(.003),np.log(2),(2,points)))
    a[:points//3]=b[:points//3]
    got,pairs=gram_columns_laguerre(a,b,beta,degree)
    mp.mp.dps=70;errs=[];selected=[(0,0),(0,degree),(degree//2,degree),(degree,degree)]
    for i,j in selected:
        k=pairs.index((i,j))
        for p in range(points):
            aa,bb=mp.mpf(float(a[p])),mp.mpf(float(b[p]));x,y=beta*aa,beta*bb;z=x*y/(x+y)
            val=0
            for m in range(i+1):
                for n in range(j+1):
                    c=mp.mpf((-2)**(m+n))*math.comb(i+4,i-m)*math.comb(j+4,j-n)/math.factorial(m)/math.factorial(n)
                    directed=mp.factorial(m+n+3)*(x**(n+2)*y**(m+2)+x**(m+2)*y**(n+2))/(2*(x+y)**(m+n+4))*mp.im((1-1j*z)**(-m-n-4))
                    val+=c*directed
            val/=mp.sqrt(mp.mpf((i+1)*(i+2)*(i+3)*(i+4))/32)*mp.sqrt(mp.mpf((j+1)*(j+2)*(j+3)*(j+4))/32)
            errs.append(abs(float(val)-got[p,k]))
    result=dict(degree=degree,points=points,pairs=selected,max_absolute_error=max(errs),max_entry=float(abs(got).max()))
    print(json.dumps(result),flush=True);return result


def search(source,n=180,degree=27,iterations=25,output=None):
    start=time.monotonic();src=json.loads(Path(source).read_text());beta=float(src['specs'][0][0])
    nodes=np.unique(np.r_[np.geomspace(1e-6,.002,35,endpoint=False),np.geomspace(.002,.6,n,endpoint=False),
        np.linspace(.6,1.4,max(30,n//3),endpoint=False),np.geomspace(1.4,100,35)])
    ii,jj=np.triu_indices(len(nodes));a,b=nodes[ii],nodes[jj];scale=np.minimum(nodes**3,1)
    ca,cb=scale[ii]/b**3,scale[jj]/a**3;norm=np.maximum(ca,cb);rr=np.arange(len(a))
    H=coo_matrix((-np.r_[ca/norm,cb/norm],(np.r_[rr,rr],np.r_[ii,jj])),shape=(len(a),len(nodes))).tocsr()
    dx=1/nodes[:-1]-1/nodes[1:];cost=.5*(np.r_[dx,0]+np.r_[0,dx])*scale
    B,pairs=gram_columns_laguerre(a,b,beta,degree);B*=2/norm[:,None]
    q=degree+1;trans=monomial_transform(degree)
    mp.mp.dps=70;exact_trans=mp.matrix(q,q)
    for nn in range(q):
        for j in range(nn+1):exact_trans[j,nn]=mp.mpf((-2)**j)*math.comb(nn+4,nn-j)/math.factorial(j)/mp.sqrt(mp.mpf((nn+1)*(nn+2)*(nn+3)*(nn+4))/32)
    dirs=[]
    for idx,(vec,weight,channel) in enumerate(zip(src['directions_raw'],src['weights'],src['channels'])):
        if weight<=1e-8 or channel!='hole':continue
        if 'directions_laguerre' in src:
            dirs.append(np.r_[src['directions_laguerre'][idx],np.zeros(q-len(src['directions_laguerre'][idx]))])
            continue
        raw=mp.matrix([mp.mpf(float(z)) for z in vec]+[mp.mpf(0)]*(q-len(vec)))
        dirs.append(np.array(list(mp.lu_solve(exact_trans,raw)),float))
    cols=[B@encode_direction(v,pairs) for v in dirs]
    history=[]
    for it in range(iterations+1):
        A=hstack([H,csr_matrix(np.column_stack(cols))]).tocsr();rhs=-2*(1-a-b)/norm
        res=linprog(np.r_[cost*1e4,np.zeros(len(cols))],A_ub=A,b_ub=rhs,bounds=(0,None),method='highs',
            options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
        if not res.success:raise RuntimeError(res.message)
        val=cost@res.x[:len(nodes)];C=(27*np.pi*val/2)**(1/3);entries=-res.ineqlin.marginals@B
        S=np.zeros((q,q))
        for z,(i,j) in zip(entries,pairs):S[i,j]=S[j,i]=z
        ew,ev=np.linalg.eigh(S)
        row=dict(iteration=it,constant=float(C),min_eigenvalue=float(ew[0]),columns=len(cols),seconds=time.monotonic()-start)
        history.append(row);print(json.dumps(row),flush=True)
        rawrat=[rational_raw_vector(v) for v in dirs]
        rawdirs=[[float(Q(z)) for z in row] for row in rawrat]
        d=dict(status='FINITE_GRID_DIAGNOSTIC_NOT_A_BOUND',family='laguerre-full-gram',constant=float(C),integral_A=float(val),
            grid=n,grid_shape='log',specs=[(beta,m) for m in range(1,q+1)],nodes=nodes.tolist(),h=(res.x[:len(nodes)]*scale).tolist(),
            directions_laguerre=[v.tolist() for v in dirs],directions_raw=rawdirs,directions_raw_rational=rawrat,
            channels=['hole']*len(dirs),
            weights=res.x[len(nodes):].tolist(),history=history,max_constraint_violation=float(np.max(A@res.x-rhs)))
        if output:Path(output).write_text(json.dumps(d,indent=2))
        if it==iterations:break
        for k in range(min(q,4)):
            if ew[k]<-1e-6:dirs.append(ev[:,k]);cols.append(B@encode_direction(ev[:,k],pairs))
    return d


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--degree',type=int,default=17);p.add_argument('--audit',action='store_true')
    p.add_argument('--source');p.add_argument('--grid',type=int,default=180);p.add_argument('--iterations',type=int,default=20);p.add_argument('--output')
    a=p.parse_args()
    if a.audit:audit(a.degree)
    else:search(a.source,a.grid,a.degree,a.iterations,a.output)
