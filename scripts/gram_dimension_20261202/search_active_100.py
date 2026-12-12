"""PSD column generation with constraint generation on the same complete grid."""
import os
os.environ['OPENBLAS_NUM_THREADS']='8';os.environ['OMP_NUM_THREADS']='1'
import sys,json,time,math,argparse,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from contextlib import nullcontext
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,csr_matrix,hstack
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/exchange_near_sharp_20261127'))
from full_gram_laguerre import gram_columns_laguerre,rational_raw_vector
from full_gram_search import encode_direction
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits=lambda **kw:nullcontext()

def nodes_for(n):
    return np.unique(np.r_[np.geomspace(1e-6,.002,35,endpoint=False),
        np.geomspace(.002,.6,n,endpoint=False),np.linspace(.6,1.4,max(30,n//3),endpoint=False),
        np.geomspace(1.4,100,35)])

def kernel_chunk(job):
    lo,a,b,D=job
    return lo,gram_columns_laguerre(a,b,4.,D-1)[0]

def basis(a,b,D,path,workers):
    pairs=list(zip(*np.triu_indices(D)));shape=(len(a),len(pairs))
    if D==0:return np.empty(shape),pairs
    meta=path.with_suffix('.ready.json')
    if meta.exists():
        m=json.loads(meta.read_text());assert m['shape']==list(shape)
        return np.memmap(path,dtype='float64',mode='r',shape=shape),pairs
    B=np.memmap(path,dtype='float64',mode='w+',shape=shape)
    chunk=2048 if D<64 else 1024
    jobs=iter((i,a[i:i+chunk],b[i:i+chunk],D) for i in range(0,len(a),chunk))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(kernel_chunk,j) for _,j in zip(range(workers*2),jobs)}
        done_count=0
        while pending:
            done,pending=wait(pending,return_when=FIRST_COMPLETED)
            for f in done:
                lo,v=f.result();B[lo:lo+len(v)]=v;done_count+=1
                j=next(jobs,None)
                if j is not None:pending.add(pool.submit(kernel_chunk,j))
            if done_count%20==0:print(json.dumps(dict(event='basis',completed_chunks=done_count,D=D)),flush=True)
    B.flush();meta.write_text(json.dumps(dict(shape=shape,D=D)))
    return B,pairs

def seeds(D,source=None):
    dirs=[np.eye(D)[i] for i in range(D)];provenance=[]
    paths=[]
    if source:paths.append(Path(source))
    else:
        paths += [ROOT/'outputs/exchange_near_sharp_20261127'/name for name in
            ['full_gram_sdp17_scaled_log180.json','full_gram_sdp27_log180.json',
             'full_gram_sdp39_warm_log360.json']]
        paths.append(ROOT/'outputs/gram_refine_20261128/selected_joint_source.json')
        # Earlier completed dimensions from this campaign are also valid warm starts.
        paths += sorted((ROOT/'outputs/gram_dimension_20261202').glob('D*/selected.json'))
    for path in paths:
        if not path.exists():continue
        d=json.loads(path.read_text());q=len(d['specs'])
        if path.name=='selected.json' and q>D:continue
        provenance.append(dict(path=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest(),original_D=q))
        for w,v in zip(d['weights'],d['directions_laguerre']):
            if w<=1e-9:continue
            x=np.zeros(D);x[:min(D,len(v))]=v[:D];norm=np.linalg.norm(x)
            if norm>1e-12:dirs.append(x/norm)
    return dirs,provenance

def cut_lp(H,C,rhs,objective,ii,jj,selected=None,tolerance=1e-8):
    """Return only after checking every original inequality; expand duals to all rows."""
    N=H.shape[1]; started=time.monotonic()
    if selected is None:
        coarse=np.zeros(N,dtype=bool)
        coarse[np.unique(np.linspace(0,N-1,min(N,40)).astype(int))]=True
        selected=(ii==jj)|(coarse[ii]&coarse[jj])
    else:selected=selected.copy()
    steps=[]
    for cut in range(100):
        ids=np.flatnonzero(selected)
        A=hstack([H[ids],csr_matrix(C[ids])]).tocsr()
        print(json.dumps(dict(event='cut_lp_start',cut=cut,rows=len(ids),columns=A.shape[1])),flush=True)
        res=linprog(objective,A_ub=A,b_ub=rhs[ids],bounds=(0,None),method='highs-ipm',
            options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,
                     'ipm_optimality_tolerance':1e-10,'small_matrix_value':2e-12,'time_limit':300,'threads':8})
        if not res.success:
            print(json.dumps(dict(event='lp_fallback',reason=res.message)),flush=True)
            res=linprog(objective,A_ub=A,b_ub=rhs[ids],bounds=(0,None),method='highs-ds',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,
                         'small_matrix_value':2e-12,'time_limit':600,'threads':8})
        if not res.success:raise RuntimeError(res.message)
        residual=H@res.x[:N]+C@res.x[N:]-rhs
        violation=float(residual.max())
        steps.append(dict(cut=cut,rows=len(ids),max_violation=violation,seconds=time.monotonic()-started))
        print(json.dumps(dict(event='cut_lp',**steps[-1])),flush=True)
        if violation<=tolerance:
            dual=np.zeros(len(rhs));dual[ids]=-res.ineqlin.marginals
            return res,dual,selected,violation,steps
        # At least the most violated constraint for every coordinate, plus the
        # largest remaining violations globally. No sampling is used to accept.
        missing=(~selected)&(residual>tolerance)
        if not missing.any():raise RuntimeError('LP selected-row residual exceeds tolerance')
        score=np.where(missing,residual,-np.inf)
        worst=np.full(N,-np.inf)
        np.maximum.at(worst,ii,score);np.maximum.at(worst,jj,score)
        add=missing&((score>=worst[ii])|(score>=worst[jj]))
        candidates=np.flatnonzero(missing);k=min(len(candidates),2*N)
        top=candidates[np.argpartition(score[candidates],len(candidates)-k)[-k:]]
        add[top]=True;selected|=add
    raise RuntimeError('Constraint generation failed to close all inequalities')


def solve(D,n,rounds,output,source=None,workers=8,basis_cache=None,iteration_offset=0):
    assert 0<=iteration_offset<=rounds
    start=time.monotonic();output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    nodes=nodes_for(n);ii,jj=np.triu_indices(len(nodes));a,b=nodes[ii],nodes[jj]
    scale=np.minimum(nodes**3,1);ca,cb=scale[ii]/b**3,scale[jj]/a**3
    norm=np.maximum(ca,cb);rr=np.arange(len(a))
    H=coo_matrix((-np.r_[ca/norm,cb/norm],(np.r_[rr,rr],np.r_[ii,jj])),shape=(len(a),len(nodes))).tocsr()
    dx=1/nodes[:-1]-1/nodes[1:];cost=.5*(np.r_[dx,0]+np.r_[0,dx])*scale
    rhs=-2*(1-a-b)/norm
    B,pairs=basis(a,b,D,Path(basis_cache) if basis_cache else output.with_suffix('.basis.dat'),workers)
    dirs,provenance=seeds(D,source);history=[]
    def columns(vectors):
        if not vectors:return np.empty((len(a),0))
        E=np.column_stack([encode_direction(v,pairs) for v in vectors])
        with threadpool_limits(limits=8,user_api='blas'):
            return (B@E)*(2/norm[:,None])
    C=columns(dirs);best=float('inf');plateau=0;selected=None
    for it in range(iteration_offset,rounds+1):
        res,dual,selected,violation,cut_steps=cut_lp(H,C,rhs,
            np.r_[cost*1e4,np.zeros(len(dirs))],ii,jj,selected)
        constant=float((27*np.pi*(cost@res.x[:len(nodes)])/2)**(1/3))
        if D:
            active=dual>1e-12
            ent=(dual[active]*(2/norm[active]))@B[active]
            S=np.zeros((D,D))
            for z,(i,j) in zip(ent,pairs):S[i,j]=S[j,i]=z
            ew,ev=np.linalg.eigh(S);mineig=float(ew[0])
        else:ew=np.array([]);mineig=0.
        history.append(dict(iteration=it,constant=constant,min_dual_eigenvalue=mineig,
                            columns=len(dirs),seconds=time.monotonic()-start,cut_steps=cut_steps))
        print(json.dumps(history[-1]),flush=True)
        keep=[i for i,w in enumerate(res.x[len(nodes):]) if w>1e-12]
        saved=[dirs[i] for i in keep];weights=res.x[len(nodes):][keep]
        rational=[rational_raw_vector(v) for v in saved]
        data=dict(status='FINITE_GRID_DIAGNOSTIC_NOT_A_BOUND',family='laguerre-full-gram',D=D,
                  constant=constant,integral_A=float(cost@res.x[:len(nodes)]),grid=n,grid_shape='log',
                  specs=[(4.,m) for m in range(1,D+1)],nodes=nodes.tolist(),h=(res.x[:len(nodes)]*scale).tolist(),
                  directions_laguerre=[v.tolist() for v in saved],directions_raw_rational=rational,
                  directions_raw=[[float(__import__('fractions').Fraction(z)) for z in row] for row in rational],
                  weights=weights.tolist(),channels=['hole']*len(saved),history=history,
                  warm_start_provenance=provenance,max_constraint_violation=violation,
                  solver='complete-grid-constraint-generation-ipm-v3',
                  rank_cap='NONE_BEYOND_D',iteration_offset=iteration_offset,configured_total_rounds=rounds,seconds=time.monotonic()-start)
        tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(output)
        plateau=plateau+1 if best-constant<1e-9 else 0;best=min(best,constant)
        if it==rounds:break
        add=[ev[:,j] for j in range(min(D,8)) if ew[j]<-1e-7]
        # Preserve active directions and append violated PSD directions.
        C=np.column_stack([C[:,keep],columns(add)]);dirs=saved+add
        # Warm-start the next restricted problem with priced rows and the
        # diagonal. All omitted rows are still checked before acceptance.
        selected &= (dual>1e-12)|(ii==jj)
    del B
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--D',type=int,required=True);p.add_argument('--grid',type=int,default=360)
    p.add_argument('--rounds',type=int,default=40);p.add_argument('--output',required=True)
    p.add_argument('--iteration-offset',type=int,default=0);p.add_argument('--source');p.add_argument('--workers',type=int,default=8);p.add_argument('--basis-cache');a=p.parse_args()
    solve(a.D,a.grid,a.rounds,a.output,a.source,a.workers,a.basis_cache,a.iteration_offset)
