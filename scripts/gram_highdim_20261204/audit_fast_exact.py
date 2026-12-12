"""Audit interval acceleration against direct exact rational derivatives."""
import json,sys,time,random,math
from pathlib import Path
import gmpy2 as g
import gmp_backend as base
import fast_exact_backend as fast
ROOT=Path(__file__).resolve().parents[2]

def cmul(x,y):return x[0]*y[0]-x[1]*y[1],x[0]*y[1]+x[1]*y[0]
def exact(t,u,beta,terms):
    z=beta*u;v=(1/(1+z*z),z/(1+z*z));vp=[(g.mpq(1),g.mpq(0))]
    for _ in range(max(p for p,k,c in terms)+2):vp.append(cmul(vp[-1],v))
    tp=[g.mpq(1)]
    for _ in range(max(k for p,k,c in terms)):tp.append(tp[-1]*t)
    out=[g.mpq(0)]*6
    for p,k,c in terms:
        out[0]+=c*tp[k]*vp[p][1];out[1]+=c*k*tp[k-1]*vp[p][1]
        out[2]+=c*p*beta*tp[k]*vp[p+1][0];out[3]+=c*k*(k-1)*tp[k-2]*vp[p][1]
        out[4]+=c*k*p*beta*tp[k-1]*vp[p+1][0];out[5]-=c*p*(p+1)*beta**2*tp[k]*vp[p+2][1]
    return out

def audit(D):
    base.enable();c=json.loads((ROOT/'outputs/gram_dimension_20261202'/f'D{D:03d}'/('active_v5' if D==128 else 'active_v3')/'certificate.json').read_text())
    terms=[(x['p'],x['k'],g.mpq(x['coefficient'])) for x in c['terms']];beta=g.mpq(c['beta'])
    rng=random.Random(4412)
    for _ in range(1000):
        a,b,c,d=[g.mpz(rng.randint(-1000,1000))*fast.S//997 for _ in range(4)]
        x=(min(a,b),max(a,b));y=(min(c,d),max(c,d));assert fast.imul(x,y)==fast.ORIGINAL_IMUL(x,y)
    points=[(g.mpq(8,9),g.mpq(1,10)),(g.mpq(1),g.mpq(1,100)),(g.mpq(3,4),g.mpq(2,5))]
    reference=[exact(t,u,beta,terms) for t,u in points]
    originals=[fast.ORIGINAL_POINT(t,u,0,0,0,beta,terms,True) for t,u in points]
    metadata=fast.enable();start=time.monotonic()
    for (t,u),ref,orig in zip(points,reference,originals):
        got=fast.kernel_data(t,u,0,0,0,beta,terms,True)
        for i in range(6):
            assert g.mpq(got[i][0],fast.S)<=ref[i]<=g.mpq(got[i][1],fast.S)
            assert orig[i][0]<=got[i][0]<=got[i][1]<=orig[i][1]
    elapsed=time.monotonic()-start
    start=time.monotonic()
    for i in range(10):fast.kernel_data(g.mpq(8,9),g.mpq(1,10)+g.mpq(i,10000),0,0,0,beta,terms,True)
    metadata.update(status='PASS_EXACT_INTERVAL_DOT_AND_DERIVATIVE_AUDIT',D=D,product_cases=1000,
                    exact_derivative_comparisons=18,three_points_seconds=elapsed,seconds_per_point=(time.monotonic()-start)/10)
    return metadata

if __name__=='__main__':
    r=audit(int(sys.argv[1]));Path(sys.argv[2]).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
