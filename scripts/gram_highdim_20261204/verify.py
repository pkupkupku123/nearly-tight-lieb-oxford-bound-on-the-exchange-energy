"""Run the frozen affine proof with exact GMP scalars, with bound source hashes."""
import argparse,hashlib,json,time
from pathlib import Path
import gmp_backend as backend

def verify(certificate,output,workers=48,chunk=8):
    meta=backend.enable();start=time.monotonic()
    print(json.dumps(dict(event='prepare_exact',certificate=certificate)),flush=True)
    backend.affine.prepared(certificate)
    print(json.dumps(dict(event='prepared_exact',seconds=time.monotonic()-start)),flush=True)
    backend.affine.run(certificate,output,workers=workers,chunk=chunk)
    d=json.loads(Path(output).read_text());d['exact_backend']=meta
    d['driver_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();d['total_seconds']=time.monotonic()-start
    Path(output).write_text(json.dumps(d,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('certificate');p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=48);p.add_argument('--chunk',type=int,default=8);a=p.parse_args()
    verify(a.certificate,a.output,a.workers,a.chunk)
