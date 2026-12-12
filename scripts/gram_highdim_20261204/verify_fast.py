"""Full continuum verification using exact accelerated arithmetic and gap bounds."""
import argparse,hashlib,json,time
from pathlib import Path
import gmp_backend as base
import fast_exact_backend as fast
import combined_gap
ORIGINAL_RANGE=base.affine.verify_range
META=None

def exact_range(job):
    d=ORIGINAL_RANGE(job);d['exact_backend']=META
    return d

def enable():
    global META
    META=fast.enable();base.affine.gap_lower=combined_gap.bound
    META['combined_gap_sha256']=hashlib.sha256(Path(combined_gap.__file__).read_bytes()).hexdigest()
    base.affine.verify_range=exact_range
    return META

def run(certificate,output,workers=48,chunk=8):
    meta=enable();start=time.monotonic()
    print(json.dumps(dict(event='prepare_exact_fast')),flush=True);base.affine.prepared(certificate)
    print(json.dumps(dict(event='prepared_exact_fast',seconds=time.monotonic()-start)),flush=True)
    base.affine.run(certificate,output,workers=workers,chunk=chunk)
    d=json.loads(Path(output).read_text());d['exact_backend']=meta
    d['driver_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();d['total_seconds']=time.monotonic()-start
    Path(output).write_text(json.dumps(d,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('certificate');p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=48);p.add_argument('--chunk',type=int,default=8);a=p.parse_args()
    run(a.certificate,a.output,a.workers,a.chunk)
