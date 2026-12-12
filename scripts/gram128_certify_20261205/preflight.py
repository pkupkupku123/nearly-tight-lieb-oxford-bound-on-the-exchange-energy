"""Recheck all exact moments and six derivatives for this new kernel."""
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/gram128_certify_20261205'
sys.path.insert(0,str(ROOT/'scripts/gram_highdim_20261204'))
import gmp_backend as base
import fast_exact_backend as fast
from fast_moments import moments
from audit_fast_exact import exact
import gmpy2 as g

def main():
    base.enable();path=ROOT/'outputs/gram128_multistart_20261204/continue_affine/evaluation/kernel.json';d=json.loads(path.read_text())
    start=time.monotonic();new=moments(d['factors'],d['specs']);fast_seconds=time.monotonic()-start
    print(json.dumps(dict(event='checking_original_exact_moments')),flush=True)
    start=time.monotonic();old=base.kernel.moments_through_three(d['factors'],d['specs']);original_seconds=time.monotonic()-start
    assert new==old
    terms=[(t['p'],t['k'],g.mpq(t['coefficient'])) for t in d['terms']];beta=g.mpq(d['beta'])
    points=[(g.mpq(8,9),g.mpq(1,10)),(g.mpq(1),g.mpq(1,100)),(g.mpq(3,4),g.mpq(2,5))]
    refs=[exact(t,u,beta,terms) for t,u in points]
    originals=[base.kernel.kernel_data(t,u,0,0,0,beta,terms,True) for t,u in points]
    metadata=fast.enable()
    for (t,u),ref,orig in zip(points,refs,originals):
        actual=fast.kernel_data(t,u,0,0,0,beta,terms,True)
        for j in range(6):
            assert g.mpq(actual[j][0],fast.S)<=ref[j]<=g.mpq(actual[j][1],fast.S)
            assert orig[j][0]<=actual[j][0]<=actual[j][1]<=orig[j][1]
    report=dict(status='PASS_NEW_KERNEL_EIGHT_EXACT_MOMENTS_AND_18_DERIVATIVES',source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                moments=[[str(v) for v in row] for row in new],fast_seconds=fast_seconds,original_seconds=original_seconds,
                derivative_comparisons=18,exact_backend=metadata,driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'preflight.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('moments','exact_backend')}),flush=True)

if __name__=='__main__':main()
