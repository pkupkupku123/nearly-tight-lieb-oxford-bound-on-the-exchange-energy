"""Standard-library audit of frozen inputs, exact integrals and stored receipts."""
import csv
import hashlib
import json
from fractions import Fraction as Q
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('Run with assertions enabled; do not use python -O.')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def local(name):
    name = str(name).replace('\\', '/')
    return ROOT / (name[name.index('outputs/'):] if 'outputs/' in name else name)

def check_manifest():
    manifest = json.loads((ROOT/'MANIFEST.json').read_text())
    for name, digest in manifest.items():
        assert sha(ROOT/name) == digest, f'Changed release file: {name}'
    original = json.loads((ROOT/'data/source_sha256.json').read_text())
    for name, digest in original.items():
        assert sha(ROOT/name) == digest, f'Changed scientific input: {name}'
    return len(manifest)

def check_one(row):
    cert = ROOT/row['certificate']
    d = json.loads(cert.read_text()); report = json.loads((ROOT/row['verification']).read_text())
    digest = sha(cert)
    assert digest == row['certificate_sha256'] == report['certificate_sha256']
    assert report['status'] == 'PASS_CONTINUOUS_EXACT_VERIFICATION'
    assert d['format'] == 'exchange-full-gram-affine-g-v1'
    assert d['D'] == (0 if row['D']==1 else row['D'])
    assert Q(d['beta']) == 4
    assert Q(d['claimed_constant']) == Q(row['claim']) == Q(report['claimed_constant'])
    x = [Q(v,d['coordinate_scale']) for v in d['edges']]
    g = [Q(v,d['g_scale']) for v in d['g_values']]
    assert len(x)==len(g) and all(a<b for a,b in zip(x,x[1:]))
    assert all(v>=0 for v in g) and all(Q(f['weight'])>=0 for f in d['factors'])
    M = Q(d['tail_bound'])
    assert x[-1]>=M and min(a**3*b for a,b in zip(x,g))>=2*M*x[0]**3
    integral = M*x[0]**2/2
    for a,b,u,v in zip(x,x[1:],g,g[1:]):
        slope=(v-u)/(b-a); intercept=u-slope*a
        integral += intercept*(b*b-a*a)/2+slope*(b**3-a**3)/3
    assert integral == Q(d['integral']) == Q(report['integral'])
    sys.path.insert(0,str(ROOT/'scripts/gram_lowdim_20261204'))
    from scalar_exact import pi_bounds
    assert Q(d['claimed_constant'])**3 >= Q(27,2)*pi_bounds()[1]*integral
    claim = Q(d['claimed_constant']); units = -((-claim.numerator*100000)//claim.denominator)
    assert row['paper_rounded_up']==f'{units//100000}.{units%100000:05d}'
    for key in ('source','parent_certificate','numerical_control_source'):
        hashkey = 'numerical_control_sha256' if key=='numerical_control_source' else key+'_sha256'
        if key in d: assert sha(local(d[key]))==d[hashkey], key
    assert sha(ROOT/'scripts/gram_lowdim_20261204/affine_verify.py')==report['verifier_sha256']
    backend = report.get('exact_backend')
    if backend:
        assert backend['decimal_places']==220
        for name,h in backend['dependency_sha256'].items(): assert sha(ROOT/name)==h
        for key,name in [('backend_sha256','gmp_backend.py'),('fast_backend_sha256','fast_exact_backend.py'),('fast_moments_sha256','fast_moments.py'),('combined_gap_sha256','combined_gap.py')]:
            if key in backend: assert sha(ROOT/'scripts/gram_highdim_20261204'/name)==backend[key]
    records=[]
    with zipfile.ZipFile(ROOT/row['records']) as z:
        assert z.testzip() is None
        for name in z.namelist(): records.append(json.loads(z.read(name)))
    records.sort(key=lambda s:s['start']); at=0
    for s in records:
        assert s['status']=='PASS_SHARD' and s['certificate_sha256']==digest
        assert s['start']==at<s['stop']
        assert Q(s['integral'])==integral and Q(s['claimed_constant'])==claim
        if backend: assert s['exact_backend']==backend
        at=s['stop']
    assert at==len(x)-1==report['intervals'] and len(records)==report['shards']
    for key in ('blocks','leaves','subdivisions'):
        assert sum(s[key] for s in records)==report[key]
    plan_path=cert.parent/'cover_plan.json'
    if plan_path.exists():
        plan=json.loads(plan_path.read_text())
        assert sha(plan_path)==report['plan_sha256'] and plan['certificate_sha256']==digest
        assert [[s['start'],s['stop']] for s in records]==plan['intervals']
    return dict(D=row['D'],claim=row['claim'],rounded=row['paper_rounded_up'],intervals=at,shards=len(records))

def main():
    files=check_manifest(); rows=json.loads((ROOT/'data/summary.json').read_text())['dimensions']
    expected=[0,1,2,4,8,16,32,64,128]
    assert [r['D'] for r in rows]==expected
    with (ROOT/'data/table_I.csv').open(newline='') as f: table=list(csv.DictReader(f))
    checked={}; results=[]
    for row,t in zip(rows,table,strict=True):
        assert int(t['D'])==row['D'] and t['paper_rounded_up']==row['paper_rounded_up']
        assert Q(t['exact_certified_bound'])==Q(row['claim']) and float(t['numerical'])==row['numerical']
        if row['certificate'] not in checked: checked[row['certificate']]=check_one(row)
        result=dict(checked[row['certificate']],D=row['D']); results.append(result)
        print(f"D={row['D']:3d}  C <= {row['paper_rounded_up']}  archived coverage PASS",flush=True)
    assert Q(rows[-1]['claim'])<=Q('1.0934789')<=Q('1.0935')
    result=dict(status='PASS_ARCHIVED_DATA_AND_EXACT_ARITHMETIC',files=files,dimensions=results,
                distinct_certificates=len(checked),archived_shards=sum(r['shards'] for r in checked.values()),
                full_continuum_verification_rerun=False)
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__': main()
