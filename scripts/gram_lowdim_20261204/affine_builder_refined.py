"""Floating discovery of affine-g controls. Acceptance is delegated to affine_verify."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,json,math,sys,time,hashlib
from pathlib import Path
from fractions import Fraction as Q
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse import coo_matrix
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'gram_dimension_20261202'))
from builder import init_worker,evaluate_chunk,allocation_lp
sys.path.insert(0,str(HERE))
from scalar_exact import pi_bounds,decimal_cube_bounds,ceiling
from search import nodes_for
from gram_certificate import derive
from full_gram_laguerre import lag_norm,rational_raw_vector

def build(source,output,grid=5760,margin=2e-6,cushion=2e-7,workers=16):
    started=time.monotonic();raw=Path(source).read_bytes();src=json.loads(raw)
    factors=[];lag=[]
    for w,v,r in zip(src['weights'],src['directions_laguerre'],src['directions_raw_rational']):
        if w<=1e-12:continue
        assert rational_raw_vector(v)==r
        weight=format(w,'.17g');factors.append(dict(weight=weight,vector=r))
        lag.append((Q(weight),[Q(format(float(z)/lag_norm(n),'.17g')) for n,z in enumerate(v)]))
    beta,terms,M=derive(factors,src['specs']);D=len(src['specs'])
    matrix=np.array([[float(sum((w*v[i]*v[j] for w,v in lag),Q(0))) for j in range(D)] for i in range(D)])
    cs,gs=10**12,10**30
    nn=np.unique(np.r_[np.geomspace(1e-6,.002,200,endpoint=False),
        np.linspace(.002,.03,max(560,grid//10),endpoint=False),
        np.linspace(.03,1.4,grid,endpoint=False),
        np.geomspace(1.4,max(2,math.ceil(M)),max(32,grid//100))])
    e=np.unique(np.rint(nn*cs).astype(np.int64));nodes=e/cs
    ii,jj=np.triu_indices(len(nodes));a,b=nodes[ii],nodes[jj]
    scale=np.minimum(nodes**3,1);ca,cb=scale[ii]/b**3,scale[jj]/a**3;norm=np.maximum(ca,cb);rr=np.arange(len(a))
    mat=coo_matrix((-np.r_[ca/norm,cb/norm],(np.r_[rr,rr],np.r_[ii,jj])),shape=(len(a),len(nodes))).tocsr()
    kernel=np.zeros(len(a));size=16384
    print(json.dumps(dict(event='evaluate_affine',nodes=len(nodes),pairs=len(a),D=D)),flush=True)
    if D:
        with ProcessPoolExecutor(max_workers=workers,initializer=init_worker,initargs=(matrix,float(beta))) as pool:
            tasks=((a[s:s+size],b[s:s+size]) for s in range(0,len(a),size))
            for i,v in enumerate(pool.map(evaluate_chunk,tasks)):kernel[i*size:i*size+len(v)]=v
    rhs=-2*(1-a-b+kernel)/norm
    dx=np.diff(nodes);cost=(np.r_[dx*(2*nodes[:-1]+nodes[1:])/6,0]+np.r_[0,dx*(nodes[:-1]+2*nodes[1:])/6])*scale/nodes**3
    floor=2*float(M)*nodes[0]**3
    res,solver=allocation_lp(mat,rhs,cost,floor/scale,ii,jj)
    g=res.x*scale/nodes**3
    # Small additive padding limited to the possible active control region.
    pad=cushion*np.minimum(1,nodes**-3)*(nodes<=1.5)
    g=g*(1+margin)+pad+floor/nodes**3
    gi=[math.ceil(float(v)*gs) for v in g]
    # Enforce the origin cross-region condition exactly after rounding.
    en=[Q(int(x),cs) for x in e]
    gi=[max(v,ceiling(2*M*en[0]**3/a**3*gs)) for a,v in zip(en,gi)]
    gg=[Q(v,gs) for v in gi]
    integral=M*en[0]**2/2+sum(((b-a)*((2*a+b)*u+(a+2*b)*v)/6 for a,b,u,v in zip(en,en[1:],gg,gg[1:])),Q(0))
    cube=Q(27,2)*pi_bounds()[1]*integral
    claim=decimal_cube_bounds(cube,cube,places=9)[1]
    data=dict(format='exchange-full-gram-affine-g-v1',status='UNVERIFIED',D=D,beta=str(beta),tail_bound=str(M),
              specs=src['specs'],factors=factors,terms=[dict(p=p,k=k,coefficient=str(c)) for p,k,c in terms],
              coordinate_scale=cs,g_scale=gs,edges=list(map(int,e)),g_values=gi,integral=str(integral),claimed_constant=str(claim),
              constant_approx=float(claim),nodal_constant=float((27*np.pi*(cost@res.x)/2)**(1/3)),
              margin=margin,cushion=cushion,grid=grid,mesh='uniform_from_0.002_refined_origin_v2',source=str(source),source_sha256=hashlib.sha256(raw).hexdigest(),
              allocation_solver=solver,seconds=time.monotonic()-started,builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(output).write_text(json.dumps(data,indent=2)+'\n');print(json.dumps({k:data[k] for k in ('D','constant_approx','nodal_constant','seconds')}),flush=True)
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--output',required=True);p.add_argument('--grid',type=int,default=5760);p.add_argument('--margin',type=float,default=2e-6);p.add_argument('--cushion',type=float,default=2e-7);p.add_argument('--workers',type=int,default=16);a=p.parse_args()
    build(a.source,a.output,a.grid,a.margin,a.cushion,a.workers)
