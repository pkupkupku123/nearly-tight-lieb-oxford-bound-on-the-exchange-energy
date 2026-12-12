"""Independent high-dimensional certificate, kernel identity and cover audit."""
import json,sys,hashlib,math,time
from pathlib import Path
import gmpy2 as g
import gmp_backend as base
from fast_moments import raw_matrix,moments
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts/gram_lowdim_20261204'))
from scalar_exact import pi_bounds

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def local_path(name):
    name=name.replace('\\','/')
    if 'outputs/' in name:return ROOT/name[name.index('outputs/'):]
    return ROOT/name
def cmul(x,y):return x[0]*y[0]-x[1]*y[1],x[0]*y[1]+x[1]*y[0]
def direct_value(a,b,beta,M,specs):
    lam=1/(beta*a)+1/(beta*b);v=(lam/(lam*lam+1),1/(lam*lam+1))
    vp=[(g.mpq(1),g.mpq(0))]
    for _ in range(2*max(m for _,m in specs)+2):vp.append(cmul(vp[-1],v))
    value=g.mpq(0)
    for i,(_,m) in enumerate(specs):
        for j,(_,n) in enumerate(specs):
            value+=M[i][j]*math.factorial(m+n+1)*vp[m+n+2][1]/(beta*a)**(m+1)/(beta*b)**(n+1)
    return value

def modular_rank(factors,D,p=1000000007):
    rows=[]
    for f in factors:
        if g.mpq(f['weight'])<=0:continue
        v=[g.mpq(x) for x in f['vector']]
        rows.append([int(x.numerator%p)*pow(int(x.denominator%p),-1,p)%p for x in v])
    rank=0
    for c in range(D):
        pivot=next((i for i in range(rank,len(rows)) if rows[i][c]),None)
        if pivot is None:continue
        rows[rank],rows[pivot]=rows[pivot],rows[rank];inv=pow(rows[rank][c],-1,p)
        rows[rank]=[(x*inv)%p for x in rows[rank]]
        for i in range(rank+1,len(rows)):
            v=rows[i][c];rows[i]=[(a-v*b)%p for a,b in zip(rows[i],rows[rank])]
        rank+=1
    assert rank==D
    return rank

def audit(path,save=True):
    started=time.monotonic();base.enable();Q=g.mpq;path=Path(path);d=json.loads(path.read_text());D=d['D']
    old=local_path(d['source']);src=json.loads(old.read_text())
    assert sha(old)==d['source_sha256']
    for key in ('factors','specs','terms','beta','tail_bound'):assert d[key]==src[key],key
    beta,terms,M=base.certificate.derive(d['factors'],d['specs'])
    assert beta==Q(d['beta']) and M==Q(d['tail_bound'])
    assert terms==[(r['p'],r['k'],Q(r['coefficient'])) for r in d['terms']]
    x=[Q(a,d['coordinate_scale']) for a in d['edges']];gv=[Q(a,d['g_scale']) for a in d['g_values']]
    integral=M*x[0]**2/2
    for a,b,u,v in zip(x,x[1:],gv,gv[1:]):
        l=(v-u)/(b-a);c=u-l*a;integral+=c*(b*b-a*a)/2+l*(b**3-a**3)/3
    assert integral==Q(d['integral'])
    assert Q(d['claimed_constant'])**3>=Q(27,2)*pi_bounds()[1]*integral
    report=json.loads((path.parent/'verified.json').read_text());digest=sha(path)
    assert report['status']=='PASS_CONTINUOUS_EXACT_VERIFICATION' and report['certificate_sha256']==digest
    assert Q(report['integral'])==integral and report['claimed_constant']==d['claimed_constant']
    assert report['verifier_sha256']==sha(ROOT/'scripts/gram_lowdim_20261204/affine_verify.py')
    assert report['driver_sha256'] in [sha(HERE/n) for n in ('verify.py','verify_fast.py','distributed.py')]
    if 'plan_sha256' in report:
        pp=path.parent/'cover_plan.json';assert sha(pp)==report['plan_sha256']
        plan=json.loads(pp.read_text());assert plan['certificate_sha256']==digest
    backend=report['exact_backend'];assert backend['backend_sha256']==sha(HERE/'gmp_backend.py')
    if 'fast_backend_sha256' in backend:
        for key,name in [('fast_backend_sha256','fast_exact_backend.py'),('fast_moments_sha256','fast_moments.py'),('combined_gap_sha256','combined_gap.py')]:assert backend[key]==sha(HERE/name)
    for name,h in backend['dependency_sha256'].items():assert sha(ROOT/name)==h
    shards=sorted((json.loads(p.read_text()) for p in (path.parent/'verified.shards').glob('*.json')),key=lambda s:s['start'])
    at=0
    for s in shards:
        assert s['status']=='PASS_SHARD' and s['certificate_sha256']==digest and s['start']==at and s['stop']>at
        assert s['claimed_constant']==d['claimed_constant'] and Q(s['integral'])==integral
        if 'fast_backend_sha256' in backend:assert s['exact_backend']==backend
        at=s['stop']
    assert at==len(x)-1==report['intervals'] and len(shards)==report['shards']
    if 'plan_sha256' in report:assert [[s['start'],s['stop']] for s in shards]==plan['intervals']
    assert d['builder_sha256']==sha(HERE/'build.py')
    assert d['curvature_padding_sha256']==sha(ROOT/'scripts/gram_lowdim_20261204/curvature_padding.py')
    assert sha(local_path(d['parent_certificate']))==d['parent_certificate_sha256']
    reference=json.loads((ROOT/'outputs/gram_highdim_20261204'/f'moments_audit{D}.json').read_text())
    assert reference['status']=='PASS_ALL_EIGHT_EXACT_MOMENTS_IDENTICAL' and reference['source_sha256']==sha(old)
    assert [[str(v) for v in row] for row in moments(d['factors'],d['specs'])]==reference['moments']
    # Direct Fourier-Laplace integration of the rational feature Gram matrix.
    matrix=raw_matrix(d['factors'],d['specs'])
    points=[(Q(1,4),Q(1,4)),(Q(1,4),Q(1,2)),(Q(1,2),Q(1))]
    for a,b in points:
        direct=direct_value(a,b,beta,matrix,d['specs'])
        iv=base.kernel.kernel_data(4*a*b/(a+b)**2,a*b/(a+b),0,0,0,beta,terms,True)[0]
        assert Q(iv[0],base.arithmetic.S)<=direct<=Q(iv[1],base.arithmetic.S)
    rank=modular_rank(d['factors'],D)
    result=dict(status='PASS_UNCHANGED_GRAM_INTEGRAL_FEATURE_RANK_AND_COVER_AUDIT',D=D,rank=rank,
                claim=d['claimed_constant'],integral=str(integral),certificate_sha256=digest,original_gram_sha256=sha(old),
                intervals=at,shards=len(shards),exact_feature_points=len(points),seconds=time.monotonic()-started)
    if save:(path.parent/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':print(json.dumps(audit(sys.argv[1]),indent=2),flush=True)
