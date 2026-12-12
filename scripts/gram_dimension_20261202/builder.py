"""Discovery-only adaptive allocation; emits the unchanged v1 certificate format.

The frozen 220-digit integer verifier is unchanged. Stable Laguerre evaluation
is parallelized only in the floating discovery stage.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,hashlib,json,math,sys,time
from pathlib import Path
from fractions import Fraction as Q
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
sys.path.insert(0,str(Path(__file__).resolve().parent/'verification'))
sys.path.append(str(Path(__file__).resolve().parents[1]/'exchange_near_sharp_20261127'))
from gram_certificate import derive
from full_gram_laguerre import lag_norm,rational_raw_vector,evaluate_laguerre
BUILDER_SOURCE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def init_worker(matrix,beta):
    global MATRIX,BETA
    MATRIX,BETA=matrix,beta


def evaluate_chunk(pair):
    return evaluate_laguerre(pair[0],pair[1],BETA,MATRIX)


def allocation_lp(mat,rhs,cost,lower,ii,jj):
    """Shift the fixed lower bound, then solve with complete-grid row checks."""
    from search_active import cut_lp
    try:
        res,dual,selected,violation,steps=cut_lp(mat,np.empty((len(rhs),0)),
            rhs-mat@lower,cost*1e5,ii,jj)
        res.x+=lower
        violation=float(np.max(mat@res.x-rhs))
        assert violation<=2e-8,violation
        return res,dict(solver='constraint-generation',selected_rows=int(selected.sum()),
                        total_rows=len(rhs),full_grid_max_violation=violation,steps=len(steps),
                        search_active_sha256=hashlib.sha256(Path(__file__).with_name('search_active.py').read_bytes()).hexdigest())
    except RuntimeError as exc:
        print(json.dumps(dict(event='allocation_full_lp_fallback',reason=str(exc))),flush=True)
        res=linprog(cost*1e5,A_ub=mat,b_ub=rhs,bounds=np.c_[lower,np.full(len(cost),np.inf)],method='highs',
                    options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not res.success:raise RuntimeError(res.message)
        return res,dict(solver='full-row-fallback',total_rows=len(rhs),
                        full_grid_max_violation=float(np.max(mat@res.x-rhs)))


def build(source,grid=2800,margin=.0005,cushion=.000005,workers=8):
    start=time.monotonic()
    raw=Path(source).read_bytes();src=json.loads(raw)
    assert all(c=='hole' for c in src['channels'])
    factors=[];lag_factors=[]
    for w,v,r in zip(src['weights'],src['directions_laguerre'],src['directions_raw_rational']):
        if w<=1e-9:continue
        assert rational_raw_vector(v)==r
        weight=format(w,'.16g')
        factors.append(dict(weight=weight,vector=r))
        lag_factors.append(dict(weight=weight,vector=[str(Q(format(float(z)/lag_norm(n),'.17g'))) for n,z in enumerate(v)]))
    beta,terms,M=derive(factors,src['specs']);q=len(src['specs'])
    matrix=[[Q(0)]*q for _ in range(q)]
    for row in lag_factors:
        w=Q(row['weight']);v=list(map(Q,row['vector']))
        for i in range(q):
            for j in range(q):matrix[i][j]+=w*v[i]*v[j]
    matrix=np.array([[float(z) for z in row] for row in matrix])
    dense=np.geomspace(1e-6,1.3,32000)
    hh=np.interp(dense,src['nodes'],src['h'])
    rate=np.sqrt(abs(np.diff(hh))/np.diff(dense))/np.sqrt(dense[:-1]*dense[1:])
    cdf=np.r_[0,np.cumsum(rate*np.diff(dense))]
    quantiles=np.interp(np.linspace(0,cdf[-1],grid),cdf,dense)
    # h'-weighted quantiles alone miss narrow kernel oscillations where h is flat.
    # A fixed cap on main-domain cell width prevents those undersampled cells.
    nodes=np.unique(np.r_[quantiles,np.geomspace(1e-6,.005,100),np.geomspace(.005,1.3,150),
                         np.linspace(.05,1.3,2601),
                         np.geomspace(1.3,max(2,math.ceil(M)),64)])
    cs,hs=10**11,10**20
    edges=np.unique(np.rint(nodes*cs).astype(np.int64));nodes=edges/cs
    ii,jj=np.triu_indices(len(nodes));a,b=nodes[ii],nodes[jj]
    scale=np.minimum(nodes**3,1);ca,cb=scale[ii]/b**3,scale[jj]/a**3
    norm=np.maximum(ca,cb);rows=np.arange(len(a))
    mat=coo_matrix((-np.r_[ca/norm,cb/norm],(np.r_[rows,rows],np.r_[ii,jj])),shape=(len(a),len(nodes))).tocsr()
    del ca,cb,rows
    print(json.dumps(dict(event='evaluate',nodes=len(nodes),pairs=len(a),features=q,workers=workers)),flush=True)
    kernel=np.empty(len(a));chunk=8192
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker,initargs=(matrix,float(beta))) as pool:
        tasks=((a[s:s+chunk],b[s:s+chunk]) for s in range(0,len(a),chunk))
        for i,value in enumerate(pool.map(evaluate_chunk,tasks)):
            kernel[i*chunk:i*chunk+len(value)]=value
    rhs=-2*(1-a-b+kernel)/norm
    del a,b,kernel,norm
    dx=1/nodes[:-1]-1/nodes[1:];cost=.5*(np.r_[dx,0]+np.r_[0,dx])*scale
    floor=2*float(M)*nodes[0]**3
    print(json.dumps(dict(event='allocation_lp',seconds=time.monotonic()-start)),flush=True)
    res,allocation_solver=allocation_lp(mat,rhs,cost,floor/scale,ii,jj)
    h=res.x*scale
    step=np.maximum(h[:-1],h[1:])*(1+margin)+floor+cushion*np.minimum(nodes[:-1]**3,1)
    allocation=[math.ceil(x*hs) for x in step];unit=10**24
    integral=M*Q(int(edges[0]),cs)**2/2+Q(sum(-((-v*cs*(int(b)-int(a))*unit)//(hs*int(a)*int(b)))
                         for a,b,v in zip(edges,edges[1:],allocation)),unit)
    cube=Q(27,2)*Q(355,113)*integral
    claim=Q(math.ceil(float(cube)**(1/3)*1e6),10**6)
    while claim**3<cube:claim+=Q(1,10**6)
    return dict(format='exchange-full-gram-same-scale-step-v1',status='UNVERIFIED',
                coordinate_scale=cs,allocation_scale=hs,edges=[int(x) for x in edges],allocation=allocation,
                claimed_constant=str(claim),integral=str(integral),source=str(source),
                source_sha256=hashlib.sha256(raw).hexdigest(),builder_grid=grid,builder_margin=margin,builder_cushion=cushion,
                grid_kind='sqrt_abs_hprime_over_a_adaptive_with_main_width_cap',main_domain_max_width=.0005,
                constant_approx=float(cube)**(1/3),
                nodal_constant=float((27*np.pi*(cost@res.x)/2)**(1/3)),seconds=time.monotonic()-start,
                specs=src['specs'],factors=factors,beta=str(beta),tail_bound=str(M),laguerre_factors=lag_factors,
                allocation_solver=allocation_solver,
                terms=[dict(p=p,k=k,coefficient=str(c)) for p,k,c in terms],
                builder_sha256=BUILDER_SOURCE_SHA256)


def selected_source(source):
    """Optional recorded run control; freeze a completed refinement before use."""
    control=Path(str(source)+'.selection.json')
    if not control.exists():return source,None
    rule=json.loads(control.read_text());candidate=Path(rule['candidate'])
    started=time.monotonic();base=json.loads(Path(source).read_text())
    chosen=None
    while time.monotonic()-started<rule['wait_seconds']:
        try:
            raw=candidate.read_bytes();probe=json.loads(raw)
            if probe['history'][-1]['iteration']>=rule['minimum_iteration']:
                if probe['constant']<base['constant']:chosen=raw
                break
        except (FileNotFoundError,ValueError,KeyError):pass
        time.sleep(15)
    if chosen is None:return source,dict(control=str(control),selected='original')
    frozen=Path(source).with_name('selected_joint_source.json')
    if frozen.exists():
        assert frozen.read_bytes()==chosen,'Frozen discovery source changed'
    else:frozen.write_bytes(chosen)
    return frozen,dict(control=str(control),original=str(source),candidate=str(candidate),
                       selected=str(frozen),sha256=hashlib.sha256(chosen).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--grid',type=int,default=2800)
    p.add_argument('--margin',type=float,default=.0005);p.add_argument('--cushion',type=float,default=.000005)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--output',required=True)
    args=p.parse_args();source,selection=selected_source(args.source)
    d=build(source,args.grid,args.margin,args.cushion,args.workers)
    if selection is not None:d['source_selection']=selection
    Path(args.output).write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps({k:d[k] for k in ['status','claimed_constant','constant_approx','nodal_constant','seconds']},indent=2),flush=True)
