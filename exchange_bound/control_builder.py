"""Optimize g for fixed rational Gram factors, then form an exact witness."""
import json
import math
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
from numba import set_num_threads
from scipy.sparse import coo_matrix
from .exact.gram import derive
from .exact.pi import ceiling, pi_bounds
from .floating_kernel import evaluate
from .laguerre import laguerre_coefficients
from .linear_program import WarmLP
from .witness import load, save


def build(source, output, grid=5760, margin=2e-6, cushion=2e-7, curvature=Q(1,2), workers=1):
    assert grid >= 2 and margin >= 0 and cushion >= 0 and curvature >= 0 and workers >= 1
    d = load(source)
    D = d['D']
    factors = [dict(weight=w, vector=v) for w,v in zip(d['w'],d['v'])]
    beta, terms, M0 = derive(factors, [(d['beta'],m) for m in range(1,D+1)], d['beta'])
    lag = [laguerre_coefficients(v) for v in d['v']]
    weights = list(map(Q, d['w']))
    matrix = np.array([[float(sum((w*v[i]*v[j] for w,v in zip(weights,lag)),Q(0)))
                        for j in range(D)] for i in range(D)])
    cs, gs = 10**12, 10**30
    nn = np.unique(np.r_[np.geomspace(1e-6,.002,200,endpoint=False),
                         np.linspace(.002,.03,max(560,grid//10),endpoint=False),
                         np.linspace(.03,1.4,grid,endpoint=False),
                         np.geomspace(1.4,max(2,math.ceil(M0)),max(32,grid//100))])
    edges = np.unique(np.rint(nn*cs).astype(np.int64))
    nodes = edges/cs
    ii,jj = np.triu_indices(len(nodes))
    a,b = nodes[ii],nodes[jj]
    scale = np.minimum(nodes**3,1)
    ca,cb = scale[ii]/b**3,scale[jj]/a**3
    norm = np.maximum(ca,cb)
    rr = np.arange(len(a))
    H = coo_matrix((-np.r_[ca/norm,cb/norm],(np.r_[rr,rr],np.r_[ii,jj])),
                   shape=(len(a),len(nodes))).tocsr()
    kernel = np.zeros(len(a))
    set_num_threads(workers)
    if D:
        for lo in range(0,len(a),250000):
            hi=min(len(a),lo+250000)
            kernel[lo:hi]=evaluate(a[lo:hi],b[lo:hi],float(beta),matrix)
            print(json.dumps(dict(event='kernel_evaluated',pairs=hi,total=len(a))),flush=True)
    rhs = -2*(1-a-b+kernel)/norm
    dx = np.diff(nodes)
    cost = (np.r_[dx*(2*nodes[:-1]+nodes[1:])/6,0]
            +np.r_[0,dx*(nodes[:-1]+2*nodes[1:])/6])*scale/nodes**3
    floor = 2*float(M0)*nodes[0]**3
    lower = floor/scale
    lp = WarmLP(H,np.empty((len(a),0)),rhs-H@lower,cost,ii,jj)
    solution,dual,violation,steps = lp.solve()
    g = (solution+lower)*scale/nodes**3
    g = g*(1+margin)+cushion*np.minimum(1,nodes**-3)*(nodes<=1.5)+floor/nodes**3
    x = [Q(int(a),cs) for a in edges]
    # Round the exact binary floating value upwards, then impose the exact origin condition.
    gi = [max(ceiling(Q(float(v))*gs),ceiling(2*M0*x[0]**3/a**3*gs)) for a,v in zip(x,g)]
    gg = [Q(v,gs) for v in gi]
    widths = [b-a for a,b in zip(x,x[1:])]
    slopes = [(b-a)/h for a,b,h in zip(gg,gg[1:],widths)]
    curv = [Q(0)]+[2*abs(v-u)/(h+k) for u,v,h,k in zip(slopes,slopes[1:],widths,widths[1:])]+[Q(0)]
    curv[0],curv[-1] = curv[1],curv[-2]
    padding = []
    for j in range(len(gi)):
        c = max(curv[max(0,j-1):min(len(gi),j+2)])
        h = max(widths[max(0,j-1):min(len(widths),j+1)])
        padding.append(ceiling(curvature*c*h*h*gs))
    gi = [v+w for v,w in zip(gi,padding)]
    gg = [Q(v,gs) for v in gi]
    A = M0*x[0]**2/2 + sum(((b-a)*((2*a+b)*u+(a+2*b)*v)/6
                           for a,b,u,v in zip(x,x[1:],gg,gg[1:])),Q(0))
    cube = Q(27,2)*pi_bounds()[1]*A
    lo,hi,unit = 0,10**12,10**12
    while Q(hi,unit)**3 < cube:
        hi *= 2
    while hi-lo > 1:
        mid = (lo+hi)//2
        if Q(mid,unit)**3 >= cube:
            hi = mid
        else:
            lo = mid
    result = dict(D=D,beta=str(beta),w=d['w'],v=d['v'],
                  x_scale=cs,x=list(map(int,edges)),g_scale=gs,g=gi,
                  M0=str(M0),J_over_2pi=str(A),C_upper=str(Q(hi,unit)))
    save(output,result)
    print(json.dumps(dict(status='BUILT_PENDING_CONTINUOUS_VERIFICATION',D=D,C_upper=result['C_upper'])),flush=True)
    return result
