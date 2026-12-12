"""Match streamed full-grid products and warm LPs to explicit Gram columns."""
import os
os.environ['OPENBLAS_NUM_THREADS']='8'
import json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,csr_matrix,hstack
from warm_lp_matrixfree import WarmLP
from kernel_columns import KernelColumns
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/exchange_near_sharp_20261127'))
from full_gram_laguerre import gram_columns_laguerre,evaluate_laguerre
from full_gram_search import encode_direction

def main():
    rng=np.random.default_rng(12345);D=8;nodes=np.geomspace(.002,3,75);N=len(nodes);ii,jj=np.triu_indices(N)
    a,b=nodes[ii],nodes[jj];scale=np.minimum(nodes**3,1);ca,cb=scale[ii]/b**3,scale[jj]/a**3;norm=np.maximum(ca,cb);rr=np.arange(len(a))
    H=coo_matrix((-np.r_[ca/norm,cb/norm],(np.r_[rr,rr],np.r_[ii,jj])),shape=(len(a),N)).tocsr();rhs=-2*(1-a-b)/norm
    dx=np.diff(nodes);cost=(np.r_[dx*(2*nodes[:-1]+nodes[1:])/6,0]+np.r_[0,dx*(nodes[:-1]+2*nodes[1:])/6])*scale/nodes**3
    B,pairs=gram_columns_laguerre(a,b,4.,D-1)
    evaluator=lambda a,b,M:evaluate_laguerre(a,b,4.,M)
    col=lambda v:KernelColumns(B,pairs,a,b,norm,v,evaluator=evaluator)
    V=np.eye(D);lp=WarmLP(H,col(V),rhs,cost,ii,jj,initial=np.flatnonzero(ii==jj));records=[]
    for step in range(5):
        x,dual,violation,cuts=lp.solve();dense=(B@np.column_stack([encode_direction(v,pairs) for v in V]))*(2/norm[:,None])
        product_error=float(np.max(abs((lp.C@x[N:])-dense@x[N:])))
        assert product_error<1e-10
        fresh=linprog(np.r_[cost*1e4,np.zeros(len(V))],A_ub=hstack([H,csr_matrix(dense)]),b_ub=rhs,bounds=(0,None),method='highs',
                      options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert fresh.success
        error=abs(cost@(x[:N]-fresh.x[:N]));assert error<2e-9,error
        assert violation<=1e-8
        records.append(dict(step=step,objective_error=error,product_error=product_error,violation=violation,cuts=len(cuts)))
        lp.prune_rows(dual,x);keep=lp.prune(x[N:]);V=V[keep]
        entries=(dual*(2/norm))@B;S=np.zeros((D,D))
        for value,(i,j) in zip(entries,pairs):S[i,j]=S[j,i]=value
        _,e=np.linalg.eigh(S);R=rng.standard_normal((4,D));R/=np.linalg.norm(R,axis=1)[:,None];new=np.vstack([e[:,:4].T,R])
        lp.append(col(new));V=np.vstack([V,new])
    report=dict(status='PASS_MATRIX_FREE_PRODUCTS_AND_LPS_VS_EXPLICIT_FULL_GRID',records=records)
    (ROOT/'outputs/gram128_multistart_20261204/matrixfree_test.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
