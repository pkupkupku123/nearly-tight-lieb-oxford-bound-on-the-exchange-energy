"""Multi-start PSD column generation with warm LPs and spectral/random enrichment."""
import os
os.environ['OPENBLAS_NUM_THREADS']='8';os.environ['OMP_NUM_THREADS']='1'
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    from contextlib import nullcontext
    threadpool_limits=lambda **kwargs:nullcontext()
from warm_lp_matrixfree import WarmLP
from kernel_columns import KernelColumns
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/gram_dimension_20261202'))
from search_active_100 import nodes_for,basis
sys.path.insert(0,str(ROOT/'scripts/exchange_near_sharp_20261127'))
from full_gram_search import encode_direction
from full_gram_laguerre import gram_columns_laguerre
OUT=ROOT/'outputs/gram128_multistart_20261204'
CONFIGS=[dict(name='continue_legacy',objective='legacy',start='best',seed=7101),
         dict(name='continue_affine',objective='affine',start='best_random',seed=7102),
         dict(name='perturbed_affine',objective='affine',start='perturb',seed=7103),
         dict(name='restart64_affine',objective='affine',start='lower',seed=7104)]

def atomic(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)

def normalized(v):
    v=np.asarray(v,dtype=float);return v/np.linalg.norm(v,axis=1)[:,None]

def initial(D,config):
    rng=np.random.default_rng(config['seed']);dims=64 if config['start']=='lower' else 128
    source=ROOT/'outputs/gram_dimension_20261202'/f'D{dims:03d}'/('active_v5' if dims==128 else 'active_v3')/'selected.json'
    raw=source.read_bytes();d=json.loads(raw);v=np.asarray(d['directions_laguerre']);v=np.pad(v,((0,0),(0,D-v.shape[1])))
    w=np.asarray(d['weights']);M=(v.T*w)@v
    spectrum,U=np.linalg.eigh(M)
    if config['start']=='perturb':
        v=normalized(U.T+.08*rng.standard_normal((D,D))/np.sqrt(D))
    elif config['start'] in ('best_random','lower'):
        q,_=np.linalg.qr(rng.standard_normal((D,D)));v=np.vstack([U[:,spectrum>1e-12].T,q[:,:64].T])
    else:v=U[:,spectrum>1e-12].T
    v=normalized(np.vstack([np.eye(D),v]))
    return v,rng,dict(source=source.relative_to(ROOT).as_posix(),source_sha256=hashlib.sha256(raw).hexdigest(),start=config['start'])

def run(lane,rounds=200,grid=720,resume=False):
    config=CONFIGS[lane];folder=OUT/config['name'];folder.mkdir(parents=True,exist_ok=True)
    prior=None
    if (folder/'candidate.json').exists():
        assert resume,'Use --resume to preserve and continue an existing candidate.'
        prior=json.loads((folder/'candidate.json').read_text())
        state=json.loads((folder/'state.json').read_text())
        if state['status']=='COMPLETE_NUMERICAL_SEARCH':return prior
        snapshot=folder/('resume_'+os.environ.get('SLURM_JOB_ID','local')+'.json')
        if not snapshot.exists():snapshot.write_bytes((folder/'candidate.json').read_bytes())
    started=time.monotonic();D=128;nodes=nodes_for(grid);N=len(nodes);ii,jj=np.triu_indices(N);a,b=nodes[ii],nodes[jj]
    scale=np.minimum(nodes**3,1);ca=scale[ii]/b**3;cb=scale[jj]/a**3;norm=np.maximum(ca,cb);rr=np.arange(len(a))
    H=coo_matrix((-np.r_[ca/norm,cb/norm],(np.r_[rr,rr],np.r_[ii,jj])),shape=(len(a),N)).tocsr();rhs=-2*(1-a-b)/norm
    if config['objective']=='legacy':
        dx=1/nodes[:-1]-1/nodes[1:];cost=.5*(np.r_[dx,0]+np.r_[0,dx])*scale
    else:
        dx=np.diff(nodes);cost=(np.r_[dx*(2*nodes[:-1]+nodes[1:])/6,0]+np.r_[0,dx*(nodes[:-1]+2*nodes[1:])/6])*scale/nodes**3
    cache=ROOT/'outputs/gram_dimension_20261202/D128/search1030.basis.dat'
    B,pairs=basis(a,b,D,cache,12)
    probe=np.array([0,len(a)//7,len(a)//2,len(a)-1]);ref,_=gram_columns_laguerre(a[probe],b[probe],4.,D-1)
    error=float(np.max(abs(B[probe]-ref)));assert error<1e-12,error
    vectors,rng,provenance=initial(D,config)
    offset=0
    if prior is not None:
        assert prior['config']==config and prior['grid']==grid
        vectors=normalized(np.vstack([np.eye(D),np.asarray(prior['directions_laguerre'])]))
        offset=prior['iterations_completed'];rng=np.random.default_rng(config['seed']+offset)
        provenance['resume_sha256']=hashlib.sha256(snapshot.read_bytes()).hexdigest()
        provenance['resume_iteration']=offset
    def columns(v):
        return KernelColumns(B,pairs,a,b,norm,v)
    print(json.dumps(dict(event='initial_columns',lane=lane,count=len(vectors))),flush=True)
    seed=prior if prior is not None else json.loads((ROOT/provenance['source']).read_text())
    initial_rows=None
    if len(seed['nodes'])==N and np.allclose(seed['nodes'],nodes,rtol=0,atol=1e-15):
        sv=np.asarray(seed['directions_laguerre']);sv=np.pad(sv,((0,0),(0,D-sv.shape[1])))
        residual=H@(np.asarray(seed['h'])/scale)+columns(sv)@np.asarray(seed['weights'])-rhs
        score=np.where(abs(rhs)>1e-7,residual/np.maximum(abs(rhs),1e-7),-np.inf)
        worst=np.full(N,-np.inf);np.maximum.at(worst,ii,score);np.maximum.at(worst,jj,score)
        mask=(ii==jj)|(score>=worst[ii])|(score>=worst[jj])
        count=min(len(score),3*N);top=np.argpartition(score,len(score)-count)[-count:];mask[top]=True
        initial_rows=np.flatnonzero(mask)
    C=columns(vectors);lp=WarmLP(H,C,rhs,cost,ii,jj,initial=initial_rows)
    history=[] if prior is None else [r for r in prior['history'] if r['iteration']<offset]
    best=float('inf') if prior is None else prior['constant']
    print(json.dumps(dict(event='ready',lane=lane,seconds=time.monotonic()-started,cache_error=error)),flush=True)
    for it in range(offset,rounds+1):
        begin=time.monotonic();x,dual,violation,steps=lp.solve();w=x[N:];constant=float((27*np.pi*(cost@x[:N])/2)**(1/3))
        ids=np.flatnonzero(dual>1e-12)
        with threadpool_limits(limits=8):ent=(dual[ids]*(2/norm[ids]))@B[ids]
        S=np.zeros((D,D))
        for value,(i,j) in zip(ent,pairs):S[i,j]=S[j,i]=value
        ew,ev=np.linalg.eigh(S);keep=w>1e-12;V=vectors[keep];W=w[keep];M=(V.T*W)@V
        row=dict(iteration=it,constant=constant,min_dual_eigenvalue=float(ew[0]),negative_eigenvalues=int((ew<-1e-7).sum()),
                 gram_trace=float(np.trace(M)),
                 control_repair_integral=sum(s.get('control_repair_integral',0.) for s in steps),
                 matrixfree_row_error=max(s.get('explicit_vs_matrixfree_error',0.) for s in steps),
                 columns=len(vectors),positive_columns=int(keep.sum()),selected_rows=len(lp.ids),max_constraint_violation=violation,
                 lp_seconds=steps[-1]['seconds'],iteration_seconds=time.monotonic()-begin,seconds=time.monotonic()-started)
        history.append(row);print(json.dumps(dict(event='iteration',lane=lane,**row)),flush=True)
        data=dict(status='FINITE_GRID_NUMERICAL_CANDIDATE_NOT_A_RIGOROUS_BOUND',D=D,beta=4,grid=grid,
                  family='laguerre-full-gram',config=config,rounds_requested=rounds,iterations_completed=it,
                  constant=constant,integral_A=float(cost@x[:N]),specs=[[4.,m] for m in range(1,D+1)],
                  nodes=nodes.tolist(),h=(x[:N]*scale).tolist(),directions_laguerre=V.tolist(),weights=W.tolist(),channels=['hole']*len(W),
                  history=history,provenance=provenance,basis_probe_error=error,seconds=time.monotonic()-started,
                  solver_version=lp.h.version(),search_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  kernel_columns_sha256=hashlib.sha256(Path(__file__).with_name('kernel_columns.py').read_bytes()).hexdigest(),
                  warm_lp_sha256=hashlib.sha256(Path(__file__).with_name('warm_lp_matrixfree.py').read_bytes()).hexdigest())
        if constant<best:best=constant;atomic(folder/'candidate.json',data)
        atomic(folder/'state.json',dict(status='RUNNING',lane=lane,config=config,best=best,**row))
        if it%25==0 or it==rounds:atomic(folder/f'checkpoint_{it:03d}.json',data)
        if it==rounds:break
        lp.prune_rows(dual,x)
        indices=lp.prune(w);vectors=vectors[indices]
        neg=np.flatnonzero(ew<-1e-7);add=[ev[:,j] for j in neg[:24]]
        if lane==1:
            me,mv=np.linalg.eigh(M);P=(mv*np.sqrt(np.maximum(me,1e-10)))@mv.T
            pe,pv=np.linalg.eigh(P@S@P)
            for j in np.flatnonzero(pe<-1e-9)[:12]:
                v=P@pv[:,j];v/=np.linalg.norm(v)
                if v@S@v<-1e-10:add.append(v)
        if len(neg):
            sub=ev[:,neg[:min(32,len(neg))]]
            for _ in range(8):
                v=sub@rng.standard_normal(sub.shape[1]);add.append(v/np.linalg.norm(v))
        if it%10==0:
            e,U=np.linalg.eigh(M);top=np.argsort(e)[-64:];add.extend(U[:,top].T)
            if lane in (1,2,3):
                sigma=(.02,.08,.25)[(it//10)%3]
                add.extend(normalized(U[:,top].T+sigma*rng.standard_normal((64,D))/np.sqrt(D)))
        if not add:
            atomic(folder/'convergence.json',dict(status='NUMERICAL_PSD_PRICING_STATIONARY',iteration=it,min_dual_eigenvalue=float(ew[0])))
            break
        add=normalized(add)
        if it==offset or it%5==0:
            me,U=np.linalg.eigh(M)
            reconstruction=(U*np.maximum(me,0))@U.T
            error=float(np.linalg.norm(reconstruction-M)/max(1,np.linalg.norm(M)))
            assert error<1e-12,error
            vectors=normalized(np.vstack([np.eye(D),U.T,add]))
            active=np.flatnonzero((dual>1e-9)|(ii==jj))
            lp=WarmLP(H,columns(vectors),rhs,cost,ii,jj,initial=active)
            print(json.dumps(dict(event='spectral_recompression',iteration=it,relative_error=error,columns=len(vectors))),flush=True)
        else:
            lp.append(columns(add));vectors=np.vstack([vectors,add])
    atomic(folder/'state.json',dict(status='COMPLETE_NUMERICAL_SEARCH',lane=lane,config=config,best=best,**history[-1]))
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('lane',type=int);p.add_argument('--rounds',type=int,default=200);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.lane,a.rounds,resume=a.resume)
