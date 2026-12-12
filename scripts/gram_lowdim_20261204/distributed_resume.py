"""Static disjoint scheduling of the unchanged exact affine verifier."""
import argparse,hashlib,json,os,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from affine_verify import prepared,verify_range,run

def work(path,output):
    start=time.monotonic();rank=int(os.environ['SLURM_PROCID']);size=int(os.environ['SLURM_NTASKS'])
    data=prepared(path);n=len(data[0]['edges'])-1
    folder=Path(output).with_suffix('.shards');folder.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for k,i in enumerate(range(0,n,16)):
        end=min(n,i+16)
        if k%size!=rank:continue
        p=folder/f'{i:06d}_{end:06d}.json'
        if p.exists():
            try:r=json.loads(p.read_text())
            except json.JSONDecodeError:r={}
            if r:
                assert r['status']=='PASS_SHARD' and r['certificate_sha256']==data[-1] and r['start']==i and r['stop']==end
                continue
        tasks.append((path,i,end))
    print(json.dumps(dict(event='assigned',rank=rank,tasks=len(tasks))),flush=True)
    with ProcessPoolExecutor(max_workers=48) as pool:
        futures=[pool.submit(verify_range,j) for j in tasks]
        for f in as_completed(futures):
            r=f.result();p=folder/f"{r['start']:06d}_{r['stop']:06d}.json"
            tmp=p.with_suffix(f'.{rank}.tmp');tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(p)
            print(json.dumps(dict(event='completed',rank=rank,start=r['start'],stop=r['stop'])),flush=True)
    (Path(output).parent/f'distributed_rank{rank}.json').write_text(json.dumps(dict(status='COMPLETE_ASSIGNED_RANGES',rank=rank,nodes=size,tasks=len(tasks),seconds=time.monotonic()-start),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('certificate');p.add_argument('--output',required=True);p.add_argument('--aggregate',action='store_true');a=p.parse_args()
    if a.aggregate:
        run(a.certificate,a.output,workers=1,chunk=16)
        d=json.loads(Path(a.output).read_text());d['distributed_scheduler_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        d['execution_note']='Resumed completed same-hash shards; static disjoint four-node scheduling; seconds is final aggregation only.'
        Path(a.output).write_text(json.dumps(d,indent=2)+'\n')
        (Path(a.output).parent/'state.json').write_text(json.dumps(dict(status='COMPLETE',D=8)))
    else:work(a.certificate,a.output)
