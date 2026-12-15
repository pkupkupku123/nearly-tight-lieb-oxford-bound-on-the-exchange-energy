"""Warm row generation for H controls with two nonzero entries per row.
Numerical search only. A separate certificate must cover every continuous pair."""
import numpy as np
import highspy as h
import time
class Lines:
    def __init__(self,x,c,scale=1.e5,co=1.e4):
        self.x=x;self.c=c
        self.tags=set()
        self.pairs=[]
        self.scale=scale
        self.co=co
        self.lp=l=h.Highs()
        for k,v in dict(output_flag=False,threads=1,small_matrix_value=1.e-12,solver='simplex',
             presolve='off',primal_feasibility_tolerance=1.e-8,dual_feasibility_tolerance=1.e-9).items():
            if l.setOptionValue(k,v)!=h.HighsStatus.kOk:raise RuntimeError((k,v))
        n=len(x)
        self.ok(l.addCols(n,c*co,np.zeros(n),np.full(n,h.kHighsInf),0,
                np.zeros(n+1,np.int32),np.empty(0,np.int32),np.empty(0)))
    @staticmethod
    def ok(t):
        if t not in (h.HighsStatus.kOk,h.HighsStatus.kWarning):raise ValueError(t)
    def update(self,i,j,v):
        n=len(self.x)
        tags=i.astype('i8')*n+j
        keys,ix=np.unique(tags,return_index=True)
        select=[u for u,k in zip(ix,keys.tolist()) if k not in self.tags]
        if not select:return 0
        self.tags.update(tags[select].tolist())
        a=i[select];b=j[select];V=v[select];m=len(select)
        coeff=(self.x[a]/self.x[b])**4
        links=(a!=b)&(coeff>=1.1e-12)
        first=np.cumsum(1+links,dtype='i')
        index=np.r_[0,first]
        col=np.empty(first[-1],dtype='i')
        data=np.empty_like(col,float)
        col[first-1]=b;data[first-1]=np.where(a==b,2.,1.)
        col[first[links]-2]=a[links];data[first[links]-2]=coeff[links]
        self.ok(self.lp.addRows(m,self.scale*V,np.full(m,h.kHighsInf),len(col),
                    index.astype('i'),col,data))
        self.pairs.append((a,b))
        return m
    def solve(self,dual=False):
        self.ok(self.lp.run())
        if self.lp.getModelStatus()!=h.HighsModelStatus.kOptimal:
            raise RuntimeError(self.lp.getModelStatus())
        sol=self.lp.getSolution()
        a=np.maximum(0.,np.asarray(sol.col_value)/self.scale)
        if not dual:return a
        return (a,*map(np.concatenate,zip(*self.pairs)),np.maximum(np.asarray(sol.row_dual),0.)/self.co)
def rows(x,c,i,j,v,tol=2.e-13,initial=None,verbose=0,dual=False,lower=None):
    z=(x[i]/x[j])**4
    q=Lines(x,c)
    if lower is not None:
        ids=np.arange(len(x),dtype='i')
        q.ok(q.lp.changeColsBounds(len(x),ids,np.maximum(0.,lower)*q.scale,np.full(len(x),h.kHighsInf)))
    active=i==j
    if initial is not None:active|=initial
    q.update(i[active],j[active],v[active])
    t=time.time()
    for k in range(65):
        a=q.solve()
        w=v-a[i]*z-a[j]
        repair=np.zeros(len(x))
        np.maximum.at(repair,j,w)
        if verbose:print('line',k,len(q.tags),max(w),c@repair,time.time()-t,flush=True)
        if np.max(w)<tol or c@repair<tol*.1:
            if lower is None:break
            q.ok(q.lp.changeColsBounds(len(x),ids,np.zeros(len(x)),np.full(len(x),h.kHighsInf)))
            lower=None
            continue
        top=np.zeros(len(x))
        np.maximum.at(top,i,w);np.maximum.at(top,j,w)
        mask=(w>tol*.1)&((w==top[i])|(w==top[j]))
        if k<6:
            need=min(len(x),len(w))
            highest=np.argpartition(w,-need)[-need:]
            mask[highest[w[highest]>tol]]=True
        if q.update(i[mask],j[mask],v[mask])==0:break
    return q.solve(True) if dual else a+repair
