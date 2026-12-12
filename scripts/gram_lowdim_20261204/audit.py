"""Independent integral, Fourier-feature, coverage, hash and rank audits."""
import argparse,json,hashlib,math,sys
from pathlib import Path
from fractions import Fraction as Q
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'gram_dimension_20261202/verification'))
from gram_certificate import derive
from verify_gram_high_precision import kernel_data
from gram_exact_arithmetic import S
from scalar_exact import pi_bounds

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cmul(x,y):return x[0]*y[0]-x[1]*y[1],x[0]*y[1]+x[1]*y[0]
def cpow(z,n):
    v=(Q(1),Q(0))
    for _ in range(n):v=cmul(v,z)
    return v
def feature_value(a,b,beta,factors,specs):
    lam=1/(beta*a)+1/(beta*b);z=(lam/(lam*lam+1),1/(lam*lam+1))
    value=Q(0);powers={}
    for row in factors:
        w=Q(row['weight']);v=list(map(Q,row['vector']))
        for i,(_,m) in enumerate(specs):
            for j,(_,n) in enumerate(specs):
                power=m+n+2
                if power not in powers:powers[power]=cpow(z,power)[1]
                value+=w*v[i]*v[j]*math.factorial(power-1)*powers[power]/(beta*a)**(m+1)/(beta*b)**(n+1)
    return value
def rank_mod(factors,D,p=1000000007):
    rows=[[Q(x).numerator*pow(Q(x).denominator,-1,p)%p for x in f['vector']] for f in factors if Q(f['weight'])>0]
    rank=0
    for col in range(D):
        pivot=next((j for j in range(rank,len(rows)) if rows[j][col]),None)
        if pivot is None:continue
        rows[rank],rows[pivot]=rows[pivot],rows[rank]
        inv=pow(rows[rank][col],-1,p);rows[rank]=[(x*inv)%p for x in rows[rank]]
        for j in range(rank+1,len(rows)):
            factor=rows[j][col];rows[j]=[(x-factor*y)%p for x,y in zip(rows[j],rows[rank])]
        rank+=1
    assert rank==D or not rows,'Need additional rank evidence'
    return rank

def audit(cert):
    d=json.loads(cert.read_text());report=cert.parent/'verified.json';r=json.loads(report.read_text())
    cs,gs=d['coordinate_scale'],d['g_scale'];x=[Q(a,cs) for a in d['edges']];g=[Q(a,gs) for a in d['g_values']]
    beta,terms,M=derive(d['factors'],d['specs']);assert M==Q(d['tail_bound'])
    # Integrate via monomial antiderivatives, independently of builder's nodal weights.
    integral=M*x[0]**2/2
    for a,b,u,v in zip(x,x[1:],g,g[1:]):
        slope=(v-u)/(b-a);intercept=u-slope*a
        integral+=intercept*(b*b-a*a)/2+slope*(b**3-a**3)/3
    assert integral==Q(d['integral'])==Q(r['integral'])
    assert Q(d['claimed_constant'])**3>=Q(27,2)*pi_bounds()[1]*integral
    assert r['status']=='PASS_CONTINUOUS_EXACT_VERIFICATION' and r['certificate_sha256']==sha(cert)
    assert r['verifier_sha256']==sha(HERE/'affine_verify.py')
    if 'distributed_scheduler_sha256' in r:assert r['distributed_scheduler_sha256']==sha(HERE/'distributed_resume.py')
    assert d['builder_sha256'] in [sha(HERE/n) for n in ('affine_builder.py','affine_builder_refined.py')]
    if 'parent_certificate_sha256' in d:
        name=d['parent_certificate'].replace('\\','/')
        prefix='outputs/gram_lowdim_20261204/'
        parent=ROOT/name[name.index(prefix):]
        assert sha(parent)==d['parent_certificate_sha256']
        assert d['curvature_padding_sha256']==sha(HERE/'curvature_padding.py')
    shards=[json.loads(p.read_text()) for p in (cert.parent/'verified.shards').glob('*.json')]
    shards.sort(key=lambda s:s['start']);cursor=0
    for s in shards:
        assert s['status']=='PASS_SHARD' and s['certificate_sha256']==sha(cert)
        assert s['start']==cursor and s['stop']>cursor
        assert s['claimed_constant']==d['claimed_constant'] and s['integral']==d['integral']
        cursor=s['stop']
    assert cursor==len(x)-1==r['intervals'] and len(shards)==r['shards']
    points=[(Q(1,1000),Q(1,1000)),(Q(1,50),Q(3,100)),(Q(1,10),Q(1,2)),(Q(1,4),Q(1,4)),
            (Q(2,5),Q(3,5)),(Q(7,10),Q(1,5)),(Q(1),Q(2)),(Q(3),Q(3))]
    for a,b in points:
        exact=feature_value(a,b,beta,d['factors'],d['specs'])
        t,z=4*a*b/(a+b)**2,beta*a*b/(a+b)
        direct=sum((c*t**k*cpow((1/(1+z*z),z/(1+z*z)),p)[1] for p,k,c in terms),Q(0))
        assert exact==direct
        iv=kernel_data(t,a*b/(a+b),0,0,0,beta,terms,True)[0]
        assert Q(iv[0],S)<=exact<=Q(iv[1],S)
    D=len(d['specs']);rank=rank_mod(d['factors'],D)
    return dict(status='PASS_INDEPENDENT_INTEGRAL_FEATURE_COVERAGE_AND_HASH_AUDIT',D=D,rank=rank,
                claimed_constant=d['claimed_constant'],constant=float(Q(d['claimed_constant'])),certificate_sha256=sha(cert),
                integral=str(integral),shards=len(shards),intervals=len(x)-1,exact_feature_points=len(points),
                builder_sha256=d['builder_sha256'],verifier_sha256=r['verifier_sha256'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('certificate');p.add_argument('--output',required=True);a=p.parse_args()
    report=audit(Path(a.certificate));Path(a.output).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
