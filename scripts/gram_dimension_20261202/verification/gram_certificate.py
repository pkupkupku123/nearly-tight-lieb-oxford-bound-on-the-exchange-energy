"""Rationalize a same-scale PSD witness and build a continuum certificate.

Building never certifies feasibility. All PSD factors, collected coefficients,
and the uniform Fourier tail bound are exact rational numbers.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse, json, math, sys, time
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def power_sums(d):
    # r^d+(1-r)^d, as a polynomial in t=4r(1-r).
    a, b = [Q(2)], [Q(1)]
    if d == 0: return a
    for _ in range(2, d+1):
        c = b + [Q(0)] * max(0, len(a)+1-len(b))
        for k, x in enumerate(a): c[k+1] -= x/4
        a, b = b, c
    return b


def derive(factors, specs):
    if not specs:
        assert not factors
        return Q(4), [], Q(1)
    beta = Q(str(specs[0][0]))
    assert beta > 0 and all(Q(str(b)) == beta and type(m) is int and m >= 1 for b,m in specs)
    orders = [m for b,m in specs]
    assert len(set(orders)) == len(orders)
    q = len(orders)
    matrix = [[Q(0) for _ in range(q)] for _ in range(q)]
    for row in factors:
        w = Q(row['weight']); v = list(map(Q, row['vector']))
        assert w >= 0 and len(v) == q
        for i in range(q):
            for j in range(q): matrix[i][j] += w*v[i]*v[j]
    coeff = {}
    tail = Q(0)
    for i,m in enumerate(orders):
        for j,n in enumerate(orders):
            p = m+n+2
            tail += matrix[i][j]*Q(math.factorial(p-1), 2**p)
            if j < i: continue
            lo,hi = min(m,n),max(m,n)
            pol = [Q(1)] if i == j else power_sums(hi-lo)
            base = matrix[i][j]*Q(math.factorial(p-1),4**(lo+1))
            for k,c in enumerate(pol):
                key = (p,lo+1+k)
                coeff[key] = coeff.get(key,Q(0)) + base*c
    assert tail >= 0
    return beta, [(p,k,c) for (p,k),c in sorted(coeff.items()) if c], 1+tail


def rationalize(source):
    src=json.loads(Path(source).read_text())
    assert all(c=='hole' for c in src['channels'])
    factors=[dict(weight=format(w,'.16g'),vector=[format(v,'.16g') for v in vec])
        for w,vec in zip(src['weights'],src['directions_raw']) if w>1e-9]
    beta,terms,M=derive(factors,src['specs'])
    return dict(specs=src['specs'],factors=factors,beta=str(beta),
        terms=[dict(p=p,k=k,coefficient=str(c)) for p,k,c in terms],tail_bound=str(M))


def derivative_moments(factors,specs):
    """Exact weighted squared norms of three scale derivatives of features."""
    totals=[[Q(0)]*3 for _ in range(2)]
    for row in factors:
        polys=[{},{},{}]
        for (_,m),c in zip(specs,map(Q,row['vector'])):
            for j,terms in enumerate([[(m,c)],[(m,(m+1)*c),(m+1,-c)],
                [(m,(m+1)*(m+2)*c),(m+1,-(2*m+4)*c),(m+2,c)]]):
                for k,x in terms:polys[j][k]=polys[j].get(k,Q(0))+x
        for measure in range(2):
            for j,pol in enumerate(polys):
                val=sum((a*b*Q(math.factorial(i+k+measure+1),2**(i+k+measure+2))
                    for i,a in pol.items() for k,b in pol.items()),Q(0))
                assert val>=0
                totals[measure][j]+=Q(row['weight'])*val
    return totals


def evaluate(a,b,witness):
    # Discovery only. longdouble may equal double on Windows; never used to certify.
    a,b=np.asarray(a,dtype=np.longdouble),np.asarray(b,dtype=np.longdouble)
    t=4*a*b/(a+b)**2; u=a*b/(a+b)
    beta=np.longdouble(str(float(Q(witness['beta']))))
    v=1/(1-1j*beta*u)
    out=np.zeros(np.broadcast_shapes(a.shape,b.shape),dtype=np.longdouble)
    powers={p:v**p for p in {term['p'] for term in witness['terms']}}
    for term in witness['terms']:
        c=Q(term['coefficient']); cc=np.longdouble(c.numerator)/np.longdouble(c.denominator)
        out += cc*t**term['k']*powers[term['p']].imag
    return out


def build(source, grid=600, margin=.004, cushion=.0001):
    start=time.monotonic();witness=rationalize(source);M=Q(witness['tail_bound'])
    cs,hs=10**11,10**20
    end=max(2,math.ceil(M))
    nodes=np.unique(np.r_[np.geomspace(1e-6,.005,max(100,grid//8),endpoint=False),
        np.geomspace(.005,.2,grid,endpoint=False),
        np.linspace(.2,1.3,max(150,grid//2),endpoint=False),np.geomspace(1.3,end,max(70,grid//8))])
    edges=np.unique(np.rint(nodes*cs).astype(np.int64));nodes=edges/cs
    ii,jj=np.triu_indices(len(nodes));a,b=nodes[ii],nodes[jj]
    scale=np.minimum(nodes**3,1);ca,cb=scale[ii]/b**3,scale[jj]/a**3
    norm=np.maximum(ca,cb);rows=np.arange(len(a))
    A=coo_matrix((-np.r_[ca/norm,cb/norm],(np.r_[rows,rows],np.r_[ii,jj])),
                 shape=(len(a),len(nodes))).tocsr()
    K=np.asarray(1-a-b+evaluate(a,b,witness),dtype=float)
    dx=1/nodes[:-1]-1/nodes[1:];cost=.5*(np.r_[dx,0]+np.r_[0,dx])*scale
    floor=2*float(M)*nodes[0]**3
    res=linprog(cost*1e5,A_ub=A,b_ub=-2*K/norm,
        bounds=np.c_[floor/scale,np.full(len(nodes),np.inf)],method='highs',
        options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not res.success:raise RuntimeError(res.message)
    h=res.x*scale
    hstep=np.maximum(h[:-1],h[1:])*(1+margin)+floor+cushion*np.minimum(nodes[:-1]**3,1)
    allocation=[math.ceil(x*hs) for x in hstep]
    unit=10**24
    integral=M*Q(int(edges[0]),cs)**2/2+Q(sum(-((-v*cs*(int(b)-int(a))*unit)//(hs*int(a)*int(b)))
        for a,b,v in zip(edges,edges[1:],allocation)),unit)
    cube=Q(27,2)*Q(355,113)*integral;claim=Q(math.ceil(float(cube)**(1/3)*1e6),10**6)
    while claim**3<cube:claim+=Q(1,10**6)
    return dict(format='exchange-full-gram-same-scale-step-v1',status='UNVERIFIED',
        coordinate_scale=cs,allocation_scale=hs,edges=[int(x) for x in edges],
        allocation=allocation,claimed_constant=str(claim),integral=str(integral),
        source=str(source),builder_grid=grid,builder_margin=margin,builder_cushion=cushion,
        constant_approx=float(cube)**(1/3),seconds=time.monotonic()-start,**witness)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--grid',type=int,default=600)
    p.add_argument('--margin',type=float,default=.004);p.add_argument('--cushion',type=float,default=.0001)
    p.add_argument('--output',required=True);a=p.parse_args()
    d=build(a.source,a.grid,a.margin,a.cushion);Path(a.output).write_text(json.dumps(d,indent=2))
    print(json.dumps({k:v for k,v in d.items() if k not in ('specs','factors','terms','edges','allocation','integral')},indent=2))
