"""Gram operators for complete-grid separation without a pair-by-ray matrix."""
import numpy as np

class KernelColumns:
    def __init__(self,B,pairs,a,b,norm,vectors,evaluator=None):
        self.B=B;self.pairs=pairs;self.a=a;self.b=b;self.norm=norm
        self.vectors=np.asarray(vectors);self.shape=(len(a),len(vectors));self.evaluator=evaluator
        i,j=np.asarray(pairs,dtype=int).reshape(-1,2).T
        self.encoded=(self.vectors[:,i]*self.vectors[:,j]*np.where(i==j,1.,2.)).T
        n=np.arange(self.vectors.shape[1],dtype=float);self.scales=np.sqrt((n+1)*(n+2)*(n+3)*(n+4)/32)

    def __getitem__(self,ids):
        if isinstance(ids,tuple):
            rows,keep=ids;assert isinstance(rows,slice) and rows==slice(None)
            return KernelColumns(self.B,self.pairs,self.a,self.b,self.norm,self.vectors[keep],self.evaluator)
        return (self.B[ids]@self.encoded)*(2/self.norm[ids,None])

    def __matmul__(self,weights):
        # Aggregate the Gram coefficients before streaming the cached basis.
        # This avoids both the full pair-by-ray matrix and repeated recurrences.
        return (self.B@(self.encoded@weights))*(2/self.norm)

    def append_operator(self,new):
        assert isinstance(new,KernelColumns) and self.B is new.B and self.norm is new.norm
        return KernelColumns(self.B,self.pairs,self.a,self.b,self.norm,np.vstack([self.vectors,new.vectors]),self.evaluator)
