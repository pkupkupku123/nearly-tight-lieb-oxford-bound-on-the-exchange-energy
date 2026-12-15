"""Optimization grid and disk-backed stable Gram basis."""
import hashlib, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from .laguerre import gram_columns_laguerre
def nodes_for(n):
    return np.unique(np.r_[np.geomspace(1e-6,.002,35,endpoint=False),
        np.geomspace(.002,.03,100,endpoint=False),np.linspace(.03,1.4,n,endpoint=False),
        np.geomspace(1.4,100,35)])

def kernel_chunk(job):
    lo,a,b,D,beta=job
    return lo,gram_columns_laguerre(a,b,beta,D-1)[0]

def basis(a,b,D,path,workers,beta=4):
    pairs=list(zip(*np.triu_indices(D)));shape=(len(a),len(pairs))
    if D==0:return np.empty(shape),pairs
    coordinate_hash=hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest()
    meta=path.with_suffix('.ready.json')
    if meta.exists():
        m=json.loads(meta.read_text())
        if (m['shape'] != list(shape) or m['coordinates'] != coordinate_hash
                or m.get('beta',4) != beta):
            raise ValueError('Use a different output name for a different grid, D or beta')
        return np.memmap(path,dtype='float64',mode='r',shape=shape),pairs
    B=np.memmap(path,dtype='float64',mode='w+',shape=shape)
    chunk=2048 if D<64 else 1024
    jobs=iter((i,a[i:i+chunk],b[i:i+chunk],D,beta) for i in range(0,len(a),chunk))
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
    B.flush();meta.write_text(json.dumps(dict(shape=shape,D=D,beta=beta,coordinates=coordinate_hash)))
    return B,pairs
