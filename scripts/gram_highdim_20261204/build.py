"""Optimize only the control, preserving the old certified rational Gram kernel."""
import os
os.environ['OPENBLAS_NUM_THREADS']='8';os.environ['OMP_NUM_THREADS']='48'
import json,sys,time,math,hashlib,argparse
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from numba import set_num_threads
import gmp_backend as backend
from fast_kernel import evaluate
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/gram_dimension_20261202'))
from builder import allocation_lp
sys.path.insert(0,str(ROOT/'scripts/gram_lowdim_20261204'))
from scalar_exact import pi_bounds,decimal_cube_bounds,ceiling
from curvature_padding import inflate

def build(D,folder,grid=5760,margin=2e-6,cushion=2e-7):
    start=time.monotonic();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    backend.enable();from gmpy2 import mpq as Q
    old=ROOT/'outputs/gram_dimension_20261202'/f'D{D:03d}'/('active_v5' if D==128 else 'active_v3')/'certificate.json'
    raw=old.read_bytes();src=json.loads(raw);M=Q(src['tail_bound']);beta=Q(src['beta'])
    # The exact factors, collected terms, and beta are copied verbatim and later rederived.
    vectors=np.array([[float(Q(z)) for z in r['vector']] for r in src['laguerre_factors']]);weights=np.array([float(Q(r['weight'])) for r in src['laguerre_factors']])
    assert len(vectors)==len(src['factors'])
    assert [r['weight'] for r in src['laguerre_factors']]==[r['weight'] for r in src['factors']]
    matrix=(vectors.T*weights)@vectors
    cs,gs=10**12,10**30
    nn=np.unique(np.r_[np.geomspace(1e-6,.002,200,endpoint=False),np.linspace(.002,.03,max(560,grid//10),endpoint=False),
                       np.linspace(.03,1.4,grid,endpoint=False),np.geomspace(1.4,max(2,int(math.ceil(M))),max(32,grid//100))])
    edges=np.unique(np.rint(nn*cs).astype(np.int64));nodes=edges/cs
    ii,jj=np.triu_indices(len(nodes));a,b=nodes[ii],nodes[jj];count=len(a)
    cache=folder/'kernel.dat';meta=folder/'kernel_cache.json'
    identity=dict(nodes_sha256=hashlib.sha256(edges.tobytes()).hexdigest(),gram_sha256=hashlib.sha256(raw).hexdigest(),
                  evaluator_sha256=hashlib.sha256(Path(__file__).with_name('fast_kernel.py').read_bytes()).hexdigest(),pairs=count)
    if meta.exists():
        assert json.loads(meta.read_text())==identity;kernel=np.memmap(cache,dtype='float64',mode='r',shape=(count,))
    else:
        kernel=np.memmap(cache,dtype='float64',mode='w+',shape=(count,));set_num_threads(48);chunk=250000
        for lo in range(0,count,chunk):
            hi=min(count,lo+chunk);kernel[lo:hi]=evaluate(a[lo:hi],b[lo:hi],float(beta),matrix)
            print(json.dumps(dict(event='kernel_evaluated',D=D,done=hi,total=count,seconds=time.monotonic()-start)),flush=True)
        kernel.flush();meta.write_text(json.dumps(identity,indent=2)+'\n')
    scale=np.minimum(nodes**3,1);ca,cb=scale[ii]/b**3,scale[jj]/a**3;norm=np.maximum(ca,cb);rr=np.arange(count)
    H=coo_matrix((-np.r_[ca/norm,cb/norm],(np.r_[rr,rr],np.r_[ii,jj])),shape=(count,len(nodes))).tocsr()
    rhs=-2*(1-a-b+kernel)/norm
    del ca,cb,rr,a,b,norm
    dx=np.diff(nodes);cost=(np.r_[dx*(2*nodes[:-1]+nodes[1:])/6,0]+np.r_[0,dx*(nodes[:-1]+2*nodes[1:])/6])*scale/nodes**3
    floor=2*float(M)*nodes[0]**3
    res,solver=allocation_lp(H,rhs,cost,floor/scale,ii,jj)
    g=res.x*scale/nodes**3
    g=g*(1+margin)+cushion*np.minimum(1,nodes**-3)*(nodes<=1.5)+floor/nodes**3
    en=[Q(int(x),cs) for x in edges]
    gi=[max(math.ceil(float(v)*gs),int(ceiling(2*M*en[0]**3/x**3*gs))) for x,v in zip(en,g)]
    gg=[Q(v,gs) for v in gi]
    integral=M*en[0]**2/2+sum(((b-a)*((2*a+b)*u+(a+2*b)*v)/6 for a,b,u,v in zip(en,en[1:],gg,gg[1:])),Q(0))
    claim=decimal_cube_bounds(Q(27,2)*pi_bounds()[1]*integral,Q(27,2)*pi_bounds()[1]*integral,9)[1]
    d=dict(format='exchange-full-gram-affine-g-v1',status='UNVERIFIED',D=D,
           beta=src['beta'],tail_bound=src['tail_bound'],specs=src['specs'],factors=src['factors'],terms=src['terms'],
           coordinate_scale=cs,g_scale=gs,edges=list(map(int,edges)),g_values=gi,integral=str(integral),claimed_constant=str(claim),
           constant_approx=float(claim),nodal_constant=float((27*np.pi*(cost@res.x)/2)**(1/3)),
           source=old.relative_to(ROOT).as_posix(),source_sha256=hashlib.sha256(raw).hexdigest(),
           gram_policy='EXACTLY_IDENTICAL_TO_PREVIOUS_CERTIFIED_FACTORS',grid=grid,margin=margin,cushion=cushion,
           allocation_solver=solver,seconds=time.monotonic()-start,builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    unpadded=folder/'unpadded_candidate.json';unpadded.write_text(json.dumps(d,indent=2)+'\n')
    inflate(unpadded,folder/'certificate.json')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('D',type=int);p.add_argument('folder');p.add_argument('--grid',type=int,default=5760);p.add_argument('--margin',type=float,default=2e-6);p.add_argument('--cushion',type=float,default=2e-7);a=p.parse_args()
    build(a.D,a.folder,a.grid,a.margin,a.cushion)
