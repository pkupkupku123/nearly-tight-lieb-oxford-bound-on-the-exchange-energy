"""PSD Gram-matrix column generation; finite-grid diagnostics, never a bound.

The unnormalized Fourier feature is k^m exp(-k), with radial measure k^2 dk.
For local feature scale beta*s, Fourier feature scales as
(beta*s)^(-m-1) k^m exp(-k/(beta*s)).
The dimensionless cross kernel is rational whenever m,n,beta are rational
integers as appropriate. No square-root constants occur in cross_raw.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,time,argparse,math
from pathlib import Path
import numpy as np
from scipy.special import gammaln
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,csr_matrix,hstack,vstack


def feature_norm(m):
    return math.sqrt(math.factorial(2*m+2)/2**(2*m+3))


def cross_raw(a,b,beta,m,gamma,n):
    """r<psi_(m,beta),psi_(n,gamma)> with common radial measure k^2 dk.

    This is directed: symmetry is cross_raw(b,a,gamma,n,beta,m).
    A rank-one vector v gives sum_ij v_i v_j cross_raw(a,b,...).
    """
    x,y=beta*a,gamma*b
    u=x*y/(x+y)
    amp=np.exp(gammaln(m+n+2)+(n+1)*np.log(x/(x+y))+(m+1)*np.log(y/(x+y)))
    return amp*((1-1j*u)**(-m-n-2)).imag


def cross_normalized(a,b,spec_i,spec_j):
    beta,m=spec_i;gamma,n=spec_j
    return cross_raw(a,b,beta,m,gamma,n)/(feature_norm(m)*feature_norm(n))


def gram_columns(a,b,specs):
    """Upper triangular matrix entries; off-diagonals symmetrized, not doubled."""
    pairs=list(zip(*np.triu_indices(len(specs))))
    cols=[]
    for i,j in pairs:
        z=cross_normalized(a,b,specs[i],specs[j])
        if i!=j:z=(z+cross_normalized(a,b,specs[j],specs[i]))/2
        cols.append(z)
    return np.column_stack(cols),pairs


def encode_direction(v,pairs):
    return np.array([(1 if i==j else 2)*v[i]*v[j] for i,j in pairs])


def search(n=100,iterations=30,density=False,output=None,basis='mixed',source=None,whiten=0,grid_shape='linear'):
    start=time.monotonic()
    nodes=np.unique(np.r_[np.geomspace(1e-5,.02,18,endpoint=False),
        np.linspace(.02,1.25,n,endpoint=False),np.geomspace(1.25,1000,40)])
    if grid_shape=='log':
        nodes=np.unique(np.r_[np.geomspace(1e-6,.002,35,endpoint=False),
            np.geomspace(.002,.6,n,endpoint=False),np.linspace(.6,1.4,max(30,n//3),endpoint=False),
            np.geomspace(1.4,100,35)])
    ii,jj=np.triu_indices(len(nodes));a,b=nodes[ii],nodes[jj]
    scale=np.minimum(nodes**3,1)
    ca,cb=scale[ii]/b**3,scale[jj]/a**3;norm=np.maximum(ca,cb)
    rr=np.arange(len(a))
    H=coo_matrix((-np.r_[ca/norm,cb/norm],(np.r_[rr,rr],np.r_[ii,jj])),
        shape=(len(a),len(nodes))).tocsr()
    dx=1/nodes[:-1]-1/nodes[1:]
    cost=.5*(np.r_[dx,0]+np.r_[0,dx])*scale
    if basis=='mixed':specs=[(float(beta),m) for beta in (.6,1.2,2.4) for m in range(1,13)]
    elif basis=='single':specs=[(1.,m) for m in range(1,19)]
    elif basis=='balanced':specs=[(float(beta/(m+1)),m) for beta in (6.,12.,24.) for m in range(1,13)]
    elif basis=='wide':specs=[(float(beta),m) for beta in (.25,.5,1.,2.,4.) for m in (1,2,3,4,6,8,12)]
    else:raise ValueError(basis)
    if source:
        src=json.loads(Path(source).read_text())
        specs=src['specs']
    q=len(specs)
    B,pairs=gram_columns(a,b,specs); B*=2/norm[:,None]
    T=np.eye(q)
    if whiten:
        overlap=np.empty((q,q))
        for i,(beta,m) in enumerate(specs):
            for j,(gamma,order_n) in enumerate(specs):
                overlap[i,j]=math.exp(gammaln(m+order_n+3)+(order_n+2)*math.log(beta)+(m+2)*math.log(gamma)
                    -(m+order_n+3)*math.log(beta+gamma))/(feature_norm(m)*feature_norm(order_n))
        ew,ev=np.linalg.eigh(overlap)
        keep=ew>whiten*ew[-1]
        T=ev[:,keep]/np.sqrt(ew[keep])
        print('Whitened dimension',T.shape[1],flush=True)
    directions=[np.eye(q)[i] for i in range(q)]
    channels=['hole']*q
    if source and 'directions_normalized' in src:
        chosen=[i for i,w in enumerate(src['weights']) if w>1e-8]
        directions=[np.array(src['directions_normalized'][i]) for i in chosen]
        channels=[src['channels'][i] for i in chosen]
    columns=[B@encode_direction(v,pairs) for v in directions]
    if density and not any(c=='density' for c in channels):
        directions+= [np.eye(q)[i] for i in range(q)]
        channels+=['density']*q
        columns+= [B@encode_direction(v,pairs) for v in directions[-q:]]
    history=[]
    for it in range(iterations+1):
        C=np.column_stack(columns)
        if density:
            mask=np.array([c=='density' for c in channels],dtype=float)
            A=vstack([hstack([H,csr_matrix(C)]),hstack([H,csr_matrix(C*mask)])]).tocsr()
            rhs=np.r_[-2*(1-a-b)/norm,np.zeros(len(a))]
        else:
            A=hstack([H,csr_matrix(C)]).tocsr();rhs=-2*(1-a-b)/norm
        res=linprog(np.r_[cost*1e4,np.zeros(len(columns))],A_ub=A,b_ub=rhs,bounds=(0,None),
            options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8},method='highs')
        if not res.success:raise RuntimeError(res.message)
        integral=cost@res.x[:len(nodes)];constant=(27*np.pi*integral/2)**(1/3)
        y=res.ineqlin.marginals
        candidates=[];mins={}
        for channel in (['hole','density'] if density else ['hole']):
            dual=-y[:len(a)] if channel=='hole' else -y[:len(a)]-y[len(a):]
            entries=dual@B
            S=np.zeros((q,q))
            for val,(i,j) in zip(entries,pairs):S[i,j]=S[j,i]=val
            eig,vec=np.linalg.eigh(T.T@S@T);vec=T@vec;mins[channel]=float(eig[0])
            for k in range(min(len(eig),4)):
                if eig[k]<-1e-6:
                    candidates.append((channel,vec[:,k],float(eig[k])))
        row=dict(iteration=it,constant=float(constant),min_eigenvalues=mins,columns=len(columns),seconds=time.monotonic()-start)
        history.append(row);print(json.dumps(row),flush=True)
        d=dict(status='FINITE_GRID_DIAGNOSTIC_NOT_A_BOUND',constant=float(constant),integral_A=float(integral),
            grid=n,grid_shape=grid_shape,basis=basis,whiten=whiten,specs=specs,nodes=nodes.tolist(),h=(res.x[:len(nodes)]*scale).tolist(),
            directions_normalized=[v.tolist() for v in directions],
            directions_raw=[(v/np.array([feature_norm(m) for beta,m in specs])).tolist() for v in directions],
            channels=channels,weights=res.x[len(nodes):].tolist(),history=history,
            max_constraint_violation=float(np.max(A@res.x-rhs)),seconds=time.monotonic()-start)
        if output:
            p=Path(output);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2))
        if it==iterations or not candidates:break
        for channel,v,eig in candidates:
            directions.append(v);channels.append(channel);columns.append(B@encode_direction(v,pairs))
    return d


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--grid',type=int,default=100)
    p.add_argument('--iterations',type=int,default=30);p.add_argument('--density',action='store_true')
    p.add_argument('--basis',default='mixed');p.add_argument('--source');p.add_argument('--output',required=True)
    p.add_argument('--whiten',type=float,default=0)
    p.add_argument('--grid-shape',choices=['linear','log'],default='linear')
    a=p.parse_args();search(a.grid,a.iterations,a.density,a.output,a.basis,a.source,a.whiten,a.grid_shape)
