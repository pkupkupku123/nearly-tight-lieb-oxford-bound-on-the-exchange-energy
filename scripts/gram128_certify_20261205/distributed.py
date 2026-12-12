"""Four-node exact-cover scheduling, preserving all completed same-hash shards."""
import argparse,hashlib,json,os,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/gram_highdim_20261204'))
import verify_fast as vf
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/gram128_certify_20261205'
DIMS=(128,)

def atomic(p,d):
    tmp=p.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def paths(D):
    folder=OUT/'affine_v2'
    return folder,folder/'certificate.json',folder/'verified.shards',folder/'cover_plan.json'

def plan():
    for D in DIMS:
        folder,cert,shards,pp=paths(D);shards.mkdir(exist_ok=True);c=json.loads(cert.read_text());n=len(c['edges'])-1;digest=sha(cert)
        done={}
        for p in shards.glob('*.json'):
            try:s=json.loads(p.read_text())
            except json.JSONDecodeError:p.rename(p.with_suffix('.incomplete'));continue
            assert s['status']=='PASS_SHARD' and s['certificate_sha256']==digest
            assert s['claimed_constant']==c['claimed_constant'] and s['integral']==c['integral']
            assert 0<=s['start']<s['stop']<=n
            done[s['start']]=s['stop']
        ranges=[];at=0;starts=sorted(done)
        while at<n:
            if at in done:stop=done[at]
            else:stop=min(n,at+2,min((s for s in starts if s>at),default=n))
            ranges.append([at,stop]);at=stop
        # A completed interval must appear intact in the new disjoint cover.
        assert all([a,b] in ranges for a,b in done.items())
        atomic(pp,dict(D=D,certificate_sha256=digest,intervals=ranges,total_cells=n,reused=len(done)))
        print(json.dumps(dict(event='planned',D=D,ranges=len(ranges),reused=len(done))),flush=True)

def worker():
    rank=int(os.environ['SLURM_PROCID']);job=os.environ['SLURM_JOB_ID'];started=time.monotonic()
    order=[128]
    completed=0
    for D in order:
        folder,cert,shards,pp=paths(D);p=json.loads(pp.read_text());assert sha(cert)==p['certificate_sha256']
        claims=folder/f'claims_{job}';claims.mkdir(exist_ok=True);ranges=iter(p['intervals'])
        def next_task():
            for a,b in ranges:
                name=f'{a:06d}_{b:06d}'
                if (shards/(name+'.json')).exists():continue
                try:(claims/name).mkdir()
                except FileExistsError:continue
                return (str(cert),a,b)
            return None
        first=next_task()
        if first is None:continue
        vf.enable();vf.base.affine.prepared(str(cert))
        with ProcessPoolExecutor(max_workers=48) as pool:
            pending={pool.submit(vf.exact_range,first)}
            for _ in range(95):
                task=next_task()
                if task is None:break
                pending.add(pool.submit(vf.exact_range,task))
            while pending:
                done,pending=wait(pending,return_when=FIRST_COMPLETED)
                for f in done:
                    r=f.result();atomic(shards/f"{r['start']:06d}_{r['stop']:06d}.json",r);completed+=1
                    print(json.dumps(dict(event='completed',rank=rank,D=D,start=r['start'],stop=r['stop'])),flush=True)
                    task=next_task()
                    if task is not None:pending.add(pool.submit(vf.exact_range,task))
    atomic(OUT/f'distributed_{job}_rank{rank}.json',dict(status='PASS_ASSIGNED_TASKS',rank=rank,completed=completed,seconds=time.monotonic()-started))

def aggregate():
    meta=vf.enable()
    for D in DIMS:
        folder,cert,shards,pp=paths(D);p=json.loads(pp.read_text());data=vf.base.affine.prepared(str(cert));n=len(data[0]['edges'])-1
        rs=[];at=0
        for a,b in p['intervals']:
            r=json.loads((shards/f'{a:06d}_{b:06d}.json').read_text())
            assert r['status']=='PASS_SHARD' and r['start']==a==at and r['stop']==b and b>a
            assert r['certificate_sha256']==data[-1]==p['certificate_sha256'] and r['exact_backend']==meta
            assert r['claimed_constant']==data[0]['claimed_constant'] and r['integral']==data[0]['integral']
            at=b;rs.append(r)
        assert at==n==p['total_cells']
        report=dict(status='PASS_CONTINUOUS_EXACT_VERIFICATION',certificate_sha256=data[-1],
                    claimed_constant=data[0]['claimed_constant'],integral=data[0]['integral'],intervals=n,shards=len(rs),
                    verifier_sha256=sha(Path(vf.base.affine.__file__)),exact_backend=meta,driver_sha256=sha(Path(__file__)),
                    plan_sha256=sha(pp),distributed_nodes=4,blocks=sum(r['blocks'] for r in rs),
                    leaves=sum(r['leaves'] for r in rs),subdivisions=sum(r['subdivisions'] for r in rs))
        atomic(folder/'verified.json',report);atomic(folder/'state.json',dict(status='COMPLETE',D=D))
        print(json.dumps(dict(status='PASS',D=D,claim=report['claimed_constant'],shards=len(rs))),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','worker','aggregate']);a=p.parse_args();globals()[a.action]()
