"""Rationalize candidates and compare controls on the same dense node sets.

Exact point checks guard kernel evaluation. This is not a continuum proof.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='8';os.environ['OMP_NUM_THREADS']='48'
import argparse,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from numba import set_num_threads
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/gram128_multistart_20261204'
sys.path.insert(0,str(ROOT/'scripts/gram_highdim_20261204'))
import gmp_backend as exact
from fast_kernel import evaluate as kernel_evaluate
sys.path.insert(0,str(ROOT/'scripts/gram_dimension_20261202'))
from builder import allocation_lp
sys.path.insert(0,str(ROOT/'scripts/exchange_near_sharp_20261127'))
import full_gram_laguerre as lag

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,data):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(p)

def prepare(source,folder):
    source=Path(source);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    exact.enable();import gmpy2 as g
    lag.Q=g.mpq;raw=source.read_bytes();s=json.loads(raw)
    if 'factors' in s:
        d={k:s[k] for k in ('specs','beta','tail_bound','factors','laguerre_factors','terms')}
    else:
        factors=[];lag_factors=[]
        for weight,v in zip(s['weights'],s['directions_laguerre']):
            if weight<=1e-12:continue
            w=format(weight,'.16g');vector=lag.rational_raw_vector(v)
            factors.append(dict(weight=w,vector=vector))
            lag_factors.append(dict(weight=w,vector=[str(g.mpq(format(float(z)/lag.lag_norm(n),'.17g'))) for n,z in enumerate(v)]))
        beta,terms,M=exact.certificate.derive(factors,s['specs'])
        d=dict(specs=s['specs'],beta=str(beta),tail_bound=str(M),factors=factors,laguerre_factors=lag_factors,
               terms=[dict(p=p,k=k,coefficient=str(c)) for p,k,c in terms])
    d.update(status='RATIONAL_PSD_KERNEL_NUMERICAL_STUDY_NOT_CONTINUUM_CERTIFIED',source=source.relative_to(ROOT).as_posix(),
             source_sha256=hashlib.sha256(raw).hexdigest(),preparer_sha256=sha(__file__))
    target=folder/'kernel.json'
    if target.exists():assert json.loads(target.read_text())==d
    else:atomic(target,d)
    matrix=matrix_of(d,g.mpq);terms=[(r['p'],r['k'],g.mpq(r['coefficient'])) for r in d['terms']]
    points=[(g.mpq(1,100),g.mpq(1,2)),(g.mpq(1,5),g.mpq(3,10)),(g.mpq(2,5),g.mpq(2,5)),
            (g.mpq(1,16),g.mpq(3,4)),(g.mpq(2,3),g.mpq(7,9)),(g.mpq(1),g.mpq(3,2))]
    set_num_threads(48);errors=[]
    for a,b in points:
        iv=exact.kernel.kernel_data(4*a*b/(a+b)**2,a*b/(a+b),0,0,0,g.mpq(d['beta']),terms,True)[0]
        val=kernel_evaluate(np.array([float(a)]),np.array([float(b)]),float(g.mpq(d['beta'])),matrix)[0]
        error=max(abs(val-float(g.mpq(z,exact.arithmetic.S))) for z in iv);assert error<1e-9*max(1,abs(val)),error
        errors.append(error)
    report=dict(status='PASS_RATIONAL_KERNEL_POINT_AUDIT_NOT_CONTINUUM_PROOF',kernel_sha256=sha(target),
                positive_factors=len(d['factors']),tail_bound=float(g.mpq(d['tail_bound'])),exact_points=len(points),
                max_float_vs_exact_error=max(errors))
    atomic(folder/'point_audit.json',report);print(json.dumps(dict(event='kernel_prepared',folder=str(folder),**report)),flush=True)
    return target

def matrix_of(d,Q):
    v=np.array([[float(Q(x)) for x in f['vector']] for f in d['laguerre_factors']]);w=np.array([float(Q(f['weight'])) for f in d['laguerre_factors']])
    return (v.T*w)@v

def refine(kernel,grid,cutoff,baseline_cache=False):
    kernel=Path(kernel);folder=kernel.parent/f'grid{grid}';folder.mkdir(exist_ok=True)
    exact.enable();import gmpy2 as g
    d=json.loads(kernel.read_text());M=float(g.mpq(d['tail_bound']));assert cutoff>=M
    oldfolder=ROOT/'outputs/gram_highdim_20261204/D128'/('affine_v1' if grid==5760 else 'affine_v2')
    assert grid in (5760,11520)
    previous=json.loads((oldfolder/'certificate.json').read_text());cs=previous['coordinate_scale'];base_edges=np.array(previous['edges'],dtype=np.int64)
    edges=base_edges
    if cutoff>base_edges[-1]/cs:
        extra=np.rint(np.geomspace(base_edges[-1]/cs,cutoff,17)[1:]*cs).astype(np.int64);edges=np.unique(np.r_[edges,extra])
    nodes=edges/cs;N=len(nodes);ii,jj=np.triu_indices(N);a,b=nodes[ii],nodes[jj];count=len(a)
    cache=folder/'kernel.dat';identity=dict(kernel_sha256=sha(kernel),node_sha256=hashlib.sha256(edges.tobytes()).hexdigest(),
                                         pairs=count,evaluator_sha256=sha(ROOT/'scripts/gram_highdim_20261204/fast_kernel.py'))
    if (folder/'cache.json').exists():
        assert json.loads((folder/'cache.json').read_text())==identity;values=np.memmap(cache,dtype='float64',mode='r',shape=(count,))
    else:
        values=np.memmap(cache,dtype='float64',mode='w+',shape=(count,));matrix=matrix_of(d,g.mpq);set_num_threads(48)
        if baseline_cache:
            frozen=ROOT/'outputs/gram_dimension_20261202/D128/active_v5/certificate.json'
            assert d['source_sha256']==sha(frozen)
            meta=json.loads((oldfolder/'kernel_cache.json').read_text())
            assert meta['gram_sha256']==sha(frozen)
            assert meta['nodes_sha256']==hashlib.sha256(base_edges.tobytes()).hexdigest()
            assert meta['evaluator_sha256']==identity['evaluator_sha256']
            original=np.memmap(oldfolder/'kernel.dat',dtype='float64',mode='r',shape=(len(base_edges)*(len(base_edges)+1)//2,))
            assert d['factors']==json.loads(frozen.read_text())['factors']
        start=time.monotonic()
        for lo in range(0,count,250000):
            hi=min(count,lo+250000)
            if baseline_cache:
                mask=jj[lo:hi]<len(base_edges);i=ii[lo:hi][mask];j=jj[lo:hi][mask]
                block=np.zeros(hi-lo);idx=i*len(base_edges)-i*(i-1)//2+j-i;block[mask]=original[idx]
                # Added tail nodes exceed the frozen kernel's exact M, so all
                # constraints touching them are automatically satisfied.
                assert np.all(a[lo:hi][~mask]+b[lo:hi][~mask]>=M)
                values[lo:hi]=block
            else:values[lo:hi]=kernel_evaluate(a[lo:hi],b[lo:hi],float(g.mpq(d['beta'])),matrix)
            if (lo//250000)%20==0:print(json.dumps(dict(event='evaluation',name=kernel.parent.name,grid=grid,done=hi,total=count,seconds=time.monotonic()-start)),flush=True)
        values.flush();atomic(folder/'cache.json',identity)
    scale=np.minimum(nodes**3,1);ca,cb=scale[ii]/b**3,scale[jj]/a**3;norm=np.maximum(ca,cb);rr=np.arange(count)
    H=coo_matrix((-np.r_[ca/norm,cb/norm],(np.r_[rr,rr],np.r_[ii,jj])),shape=(count,N)).tocsr();rhs=-2*(1-a-b+values)/norm
    del ca,cb,rr,a,b,norm
    dx=np.diff(nodes);cost=(np.r_[dx*(2*nodes[:-1]+nodes[1:])/6,0]+np.r_[0,dx*(nodes[:-1]+2*nodes[1:])/6])*scale/nodes**3
    floor=2*M*nodes[0]**3;result,solver=allocation_lp(H,rhs,cost,floor/scale,ii,jj)
    constant=float((27*np.pi*(cost@result.x)/2)**(1/3))
    report=dict(status='FULL_GRID_NUMERICAL_CONTROL_OPTIMUM_NOT_A_RIGOROUS_BOUND',constant=constant,grid=grid,cutoff=cutoff,nodes=N,
                kernel_sha256=sha(kernel),node_sha256=identity['node_sha256'],solver=solver,control_integral=float(cost@result.x),
                control_h=(result.x*scale).tolist(),coordinate_scale=int(cs),edges=edges.tolist(),evaluator_sha256=sha(__file__))
    atomic(folder/'result.json',report);print(json.dumps(dict(event='refined',name=kernel.parent.name,grid=grid,constant=constant)),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('prepare');a.add_argument('source');a.add_argument('folder')
    a=sub.add_parser('refine');a.add_argument('kernel');a.add_argument('--grid',type=int,required=True);a.add_argument('--cutoff',type=int,required=True);a.add_argument('--baseline-cache',action='store_true')
    a=p.parse_args()
    if a.action=='prepare':prepare(a.source,a.folder)
    else:refine(a.kernel,a.grid,a.cutoff,a.baseline_cache)
