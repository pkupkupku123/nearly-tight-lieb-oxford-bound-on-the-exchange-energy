"""Independent audit of exact kernel identity, integral, arithmetic and full cover."""
import hashlib,importlib.util,json,sys,time
if not __debug__:raise RuntimeError('Exact certificate audit requires Python assertions enabled.')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'outputs/gram128_certify_20261205'
sys.path.insert(0,str(ROOT/'scripts/gram_highdim_20261204'))
import gmpy2 as g
import gmp_backend as base
from fast_moments import raw_matrix,moments
from scalar_exact import pi_bounds
spec=importlib.util.spec_from_file_location('frozen_feature_audit',ROOT/'scripts/gram_highdim_20261204/audit.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def local(name):
    name=name.replace('\\','/')
    return ROOT/('outputs/'+name.split('outputs/',1)[1]) if 'outputs/' in name else ROOT/name

def audit(save=True):
    start=time.monotonic();base.enable();Q=g.mpq;folder=OUT/'affine_v2';path=folder/'certificate.json';d=json.loads(path.read_text());digest=sha(path)
    source=local(d['source']);src=json.loads(source.read_text());assert sha(source)==d['source_sha256']=='0a568d87f468c1856560f19baca4d280e9a5e67c30bb833fe139b3b1f65b5596'
    assert all(Q(f['weight'])>0 for f in d['factors']) and d['D']==128
    for key in ('factors','specs','terms','beta','tail_bound'):assert d[key]==src[key]
    beta,terms,M=base.certificate.derive(d['factors'],d['specs'])
    assert beta==Q(d['beta']) and M==Q(d['tail_bound'])
    assert terms==[(r['p'],r['k'],Q(r['coefficient'])) for r in d['terms']]
    x=[Q(a,d['coordinate_scale']) for a in d['edges']];v=[Q(a,d['g_scale']) for a in d['g_values']]
    integral=M*x[0]**2/2
    for a,b,u,w in zip(x,x[1:],v,v[1:]):
        slope=(w-u)/(b-a);intercept=u-slope*a
        integral+=intercept*(b*b-a*a)/2+slope*(b**3-a**3)/3
    assert integral==Q(d['integral']) and Q(d['claimed_constant'])**3>=Q(27,2)*pi_bounds()[1]*integral
    report=json.loads((folder/'verified.json').read_text());plan=json.loads((folder/'cover_plan.json').read_text())
    assert report['status']=='PASS_CONTINUOUS_EXACT_VERIFICATION'
    assert report['certificate_sha256']==plan['certificate_sha256']==digest
    assert report['claimed_constant']==d['claimed_constant'] and Q(report['integral'])==integral
    assert report['verifier_sha256']==sha(ROOT/'scripts/gram_lowdim_20261204/affine_verify.py')
    assert report['driver_sha256']==sha(HERE/'distributed.py') and report['plan_sha256']==sha(folder/'cover_plan.json')
    backend=report['exact_backend'];assert backend['decimal_places']==220
    for key,name in [('backend_sha256','gmp_backend.py'),('fast_backend_sha256','fast_exact_backend.py'),('fast_moments_sha256','fast_moments.py'),('combined_gap_sha256','combined_gap.py')]:
        assert backend[key]==sha(ROOT/'scripts/gram_highdim_20261204'/name)
    for name,h in backend['dependency_sha256'].items():assert sha(ROOT/name)==h
    for name,h in json.loads((OUT/'immutable_inputs.json').read_text()).items():assert sha(ROOT/name)==h
    shards=sorted((json.loads(p.read_text()) for p in (folder/'verified.shards').glob('*.json')),key=lambda r:r['start'])
    at=0
    for s in shards:
        assert s['status']=='PASS_SHARD' and s['certificate_sha256']==digest and s['start']==at<s['stop']
        assert s['exact_backend']==backend and s['claimed_constant']==d['claimed_constant'] and Q(s['integral'])==integral
        at=s['stop']
    assert at==len(x)-1==report['intervals']==plan['total_cells'] and len(shards)==report['shards']
    assert [[s['start'],s['stop']] for s in shards]==plan['intervals']
    for count in ('blocks','leaves','subdivisions'):assert sum(s[count] for s in shards)==report[count]
    assert d['builder_sha256']==sha(HERE/'build.py')
    assert d['curvature_padding_sha256']==sha(ROOT/'scripts/gram_lowdim_20261204/curvature_padding.py')
    assert sha(local(d['parent_certificate']))==d['parent_certificate_sha256']
    control=json.loads(local(d['numerical_control_source']).read_text())
    assert sha(local(d['numerical_control_source']))==d['numerical_control_sha256']
    assert control['kernel_sha256']==sha(source) and d['edges']==control['edges'] and d['nodal_constant']==control['constant']
    pre=json.loads((OUT/'preflight.json').read_text())
    assert pre['status']=='PASS_NEW_KERNEL_EIGHT_EXACT_MOMENTS_AND_18_DERIVATIVES' and pre['source_sha256']==sha(source)
    assert pre['driver_sha256']==sha(HERE/'preflight.py')
    assert [[str(z) for z in row] for row in moments(d['factors'],d['specs'])]==pre['moments']
    matrix=raw_matrix(d['factors'],d['specs'])
    for a,b in [(Q(1,4),Q(1,4)),(Q(1,4),Q(1,2)),(Q(1,2),Q(1))]:
        direct=ref.direct_value(a,b,beta,matrix,d['specs'])
        iv=base.kernel.kernel_data(4*a*b/(a+b)**2,a*b/(a+b),0,0,0,beta,terms,True)[0]
        assert Q(iv[0],base.arithmetic.S)<=direct<=Q(iv[1],base.arithmetic.S)
    rank=ref.modular_rank(d['factors'],128)
    result=dict(status='PASS_EXACT_KERNEL_INTEGRAL_RANK_AND_EXHAUSTIVE_COVER_AUDIT',D=128,rank=rank,assertions_enabled=True,
                certificate_sha256=digest,source_sha256=sha(source),claimed_constant=d['claimed_constant'],integral=str(integral),
                intervals=at,shards=len(shards),exact_feature_points=3,numerical=d['nodal_constant'],seconds=time.monotonic()-start)
    if save:(folder/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':print(json.dumps(audit(),indent=2),flush=True)
