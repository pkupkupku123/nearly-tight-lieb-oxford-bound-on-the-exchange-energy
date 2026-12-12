"""Persistent HiGHS LP with complete-grid separation; discovery only."""
import time
import numpy as np
from scipy.sparse import csr_matrix,csc_matrix,hstack
import highspy

class WarmLP:
    def __init__(self,H,C,rhs,cost,ii,jj,initial=None,threads=8):
        self.H=H;self.C=C if hasattr(C, "append_operator") else np.asarray(C);self.rhs=rhs;self.cost=cost;self.ii=ii;self.jj=jj;self.N=len(cost)
        self.ids=np.empty(0,dtype=np.int64);self.mask=np.zeros(len(rhs),dtype=bool);self.first=True
        first=H.indptr[:-1];last=H.indptr[1:]-1
        dominant=np.where(H.data[first]<=H.data[last],first,last)
        self.repair_columns=H.indices[dominant];self.repair_scales=-H.data[dominant]
        assert np.all(self.repair_scales>0)
        self.h=highspy.Highs()
        for name,value in dict(output_flag=False,threads=threads,small_matrix_value=2e-12,
                               primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9,
                               ipm_optimality_tolerance=1e-10,time_limit=180.).items():
            assert self.h.setOptionValue(name,value)==highspy.HighsStatus.kOk,(name,value)
        costs=np.r_[cost*1e4,np.zeros(C.shape[1])];n=len(costs)
        self.ok(self.h.addCols(n,costs,np.zeros(n),np.full(n,highspy.kHighsInf),0,np.zeros(n+1,np.int32),np.empty(0,np.int32),np.empty(0)))
        if initial is None:
            coarse=np.zeros(self.N,bool);coarse[np.unique(np.linspace(0,self.N-1,min(self.N,40)).astype(int))]=True
            initial=np.flatnonzero((ii==jj)|(coarse[ii]&coarse[jj]))
        self.add_rows(np.asarray(initial,dtype=np.int64))

    @staticmethod
    def ok(status):
        assert status in (highspy.HighsStatus.kOk,highspy.HighsStatus.kWarning),status

    def add_rows(self,ids):
        ids=np.unique(ids);ids=ids[~self.mask[ids]]
        if not len(ids):return
        A=hstack([self.H[ids],csr_matrix(self.C[ids])],format='csr');A.eliminate_zeros()
        self.ok(self.h.addRows(len(ids),np.full(len(ids),-highspy.kHighsInf),self.rhs[ids],A.nnz,
                              A.indptr.astype(np.int32),A.indices.astype(np.int32),A.data))
        self.ids=np.r_[self.ids,ids];self.mask[ids]=True

    def solve(self,tolerance=1e-8):
        started=time.monotonic();steps=[]
        for cut in range(100):
            self.h.setOptionValue('solver','ipm' if self.first else 'simplex')
            self.h.setOptionValue('presolve','on' if self.first else 'off')
            self.h.setOptionValue('time_limit',self.h.getRunTime()+300.)
            self.h.run();status=self.h.getModelStatus()
            if status!=highspy.HighsModelStatus.kOptimal:
                self.h.setOptionValue('solver','simplex' if self.first else 'ipm')
                self.h.setOptionValue('presolve','on');self.h.setOptionValue('time_limit',self.h.getRunTime()+600.)
                self.h.run();status=self.h.getModelStatus()
            if status!=highspy.HighsModelStatus.kOptimal:raise RuntimeError(str(status))
            self.first=False;s=self.h.getSolution();x=np.asarray(s.col_value)
            residual=self.H@x[:self.N]+self.C@x[self.N:]-self.rhs
            violation=float(residual.max());info=self.h.getInfo()
            steps.append(dict(cut=cut,rows=len(self.ids),violation=violation,lp_iterations=info.simplex_iteration_count,
                              seconds=time.monotonic()-started))
            if violation<=tolerance:
                dual=np.zeros(len(self.rhs));dual[self.ids]=-np.asarray(s.row_dual)
                assert dual.min()>-1e-8
                return x,dual,violation,steps
            missing=(~self.mask)&(residual>tolerance)
            if not missing.any():
                if violation>1e-6:raise RuntimeError(f'Selected-row violation too large to repair: {violation}')
                worst=np.argsort(residual)[-16:]
                explicit=self.H[worst]@x[:self.N]+self.C[worst]@x[self.N:]-self.rhs[worst]
                delta=np.zeros(self.N)
                np.maximum.at(delta,self.repair_columns,np.maximum(residual+1e-12,0)/self.repair_scales)
                x=x.copy();x[:self.N]+=delta
                repaired=self.H@x[:self.N]+self.C@x[self.N:]-self.rhs
                assert repaired.max()<=tolerance,float(repaired.max())
                steps[-1].update(control_repair_integral=float(self.cost@delta),
                                 explicit_vs_matrixfree_error=float(np.max(abs(explicit-residual[worst]))),
                                 repaired_violation=float(repaired.max()))
                dual=np.zeros(len(self.rhs));dual[self.ids]=-np.asarray(s.row_dual)
                return x,dual,float(repaired.max()),steps
            score=np.where(missing,residual,-np.inf);worst=np.full(self.N,-np.inf)
            np.maximum.at(worst,self.ii,score);np.maximum.at(worst,self.jj,score)
            add=missing&((score>=worst[self.ii])|(score>=worst[self.jj]))
            ids=np.flatnonzero(missing);k=min(len(ids),2*self.N)
            top=ids[np.argpartition(score[ids],len(ids)-k)[-k:]];add[top]=True
            self.add_rows(np.flatnonzero(add))
        raise RuntimeError('Constraint separation did not close')

    def append(self,new):
        if not new.shape[1]:return
        A=csc_matrix(new[self.ids]);A.eliminate_zeros();n=new.shape[1]
        self.ok(self.h.addCols(n,np.zeros(n),np.zeros(n),np.full(n,highspy.kHighsInf),A.nnz,
                              A.indptr.astype(np.int32),A.indices.astype(np.int32),A.data))
        self.C=self.C.append_operator(new) if hasattr(self.C, "append_operator") else np.column_stack([self.C,new])

    def prune(self,weights):
        basis=self.h.getBasis();basic=np.array([v==highspy.HighsBasisStatus.kBasic for v in basis.col_status[self.N:]])
        keep=(weights>1e-11)|basic;drop=np.flatnonzero(~keep)
        if len(drop):
            self.ok(self.h.deleteCols(len(drop),(self.N+drop).astype(np.int32)))
            self.C=self.C[:,keep]
        return np.flatnonzero(keep)

    def prune_rows(self,dual,x):
        keep=(dual[self.ids]>1e-12)|(self.ii[self.ids]==self.jj[self.ids])
        drop=np.flatnonzero(~keep)
        if len(drop):
            self.ok(self.h.deleteRows(len(drop),drop.astype(np.int32)));self.mask[self.ids[drop]]=False;self.ids=self.ids[keep]
