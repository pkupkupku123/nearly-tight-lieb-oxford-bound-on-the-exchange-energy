"""Portable release entry point; frozen scientific files are never rewritten."""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parent
if not __debug__: raise RuntimeError('Do not run with python -O.')

def rows(): return json.loads((ROOT/'data/summary.json').read_text())['dimensions']
def row(D): return next(r for r in rows() if r['D']==D)
def load(name,path):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module

def audit(D):
    r=row(D);cert=ROOT/r['certificate'];folder=cert.parent/'verified.shards'
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT/r['records']) as z:
        for name in z.namelist():
            assert Path(name).name==name and name.endswith('.json')
            dest=folder/name;raw=z.read(name)
            if dest.exists(): assert dest.read_bytes()==raw
            else: dest.write_bytes(raw)
    if D<=8:
        mod=load('release_audit',ROOT/'scripts/gram_lowdim_20261204/audit.py');result=mod.audit(cert)
    elif D<128:
        mod=load('release_audit',ROOT/'scripts/gram_highdim_20261204/audit.py');result=mod.audit(cert,save=False)
    else:
        mod=load('release_audit',ROOT/'scripts/gram128_certify_20261205/audit.py');result=mod.audit(save=False)
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/f'results/audit_D{D:03d}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)

def verify(D,workers,smoke=False,input_path=None,output_path=None):
    r=row(D);cert=Path(input_path).resolve() if input_path else ROOT/r['certificate']
    if input_path: D=json.loads(cert.read_text())['D']
    if D>=16:
        fast=load('verify_fast',ROOT/'scripts/gram_highdim_20261204/verify_fast.py')
        meta=fast.enable();verifier=fast.base.affine
    else:
        verifier=load('affine_verify',ROOT/'scripts/gram_lowdim_20261204/affine_verify.py');meta=None
    prepared=verifier.prepared(str(cert));n=len(prepared[0]['edges'])-1
    if smoke:
        # Pick a small archived band that required leaf-level verification, then
        # recompute it from the certificate without using its acceptance result.
        with zipfile.ZipFile(ROOT/r['records']) as z:
            candidates=[json.loads(z.read(name)) for name in z.namelist()]
        candidate=min((s for s in candidates if s['leaves']>=20),key=lambda s:s['seconds'])
        result=verifier.verify_range((str(cert),candidate['start'],candidate['stop']))
        assert result['status']=='PASS_SHARD'
        result['scope']='ONE_FRESH_INTERIOR_BAND_NOT_THE_COMPLETE_PROOF'
    else:
        output=Path(output_path).resolve() if output_path else ROOT/f'results/verify_D{D:03d}.json'
        assert not output.is_relative_to(ROOT/'outputs'), 'Keep frozen data unchanged; write under results/.'
        output.parent.mkdir(parents=True,exist_ok=True)
        if workers>1:
            if 'fork' not in multiprocessing.get_all_start_methods():
                raise RuntimeError('Parallel exact verification requires Linux/WSL; use --workers 1 on Windows.')
            multiprocessing.set_start_method('fork',force=True)
            if D>=16: fast.run(str(cert),str(output),workers,8)
            else: verifier.run(str(cert),str(output),workers,8)
            return
        folder=output.with_suffix('.shards');folder.mkdir(parents=True,exist_ok=True)
        receipts=[]
        for start in range(0,n,8):
            stop=min(start+8,n);p=folder/f'{start:06d}_{stop:06d}.json'
            if p.exists():
                item=json.loads(p.read_text())
                assert item['certificate_sha256']==prepared[-1] and item['status']=='PASS_SHARD'
                assert (item['start'],item['stop'])==(start,stop)
                if meta: assert item['exact_backend']==meta
            else:
                item=verifier.verify_range((str(cert),start,stop));p.write_text(json.dumps(item,indent=2)+'\n')
            receipts.append(item)
            print(json.dumps(dict(event='verified',start=start,stop=stop,total=n)),flush=True)
        result=dict(status='PASS_CONTINUOUS_EXACT_VERIFICATION',certificate_sha256=prepared[-1],
                    claimed_constant=prepared[0]['claimed_constant'],integral=prepared[0]['integral'],
                    intervals=n,shards=len(receipts),exact_backend=meta,
                    verifier_sha256=hashlib.sha256(Path(verifier.__file__).read_bytes()).hexdigest(),
                    release_entry_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    **{key:sum(s[key] for s in receipts) for key in ('blocks','leaves','subdivisions')})
    dest=ROOT/f'results/smoke_D{D:03d}.json' if smoke else output
    dest.parent.mkdir(exist_ok=True);dest.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)

def optimize(D,grid,rounds,workers):
    dest=ROOT/f'results/optimization_D{D:03d}';dest.mkdir(parents=True,exist_ok=True)
    if D<128:
        source=ROOT/(f'outputs/gram_lowdim_20261204/D{D:03d}/selected.json' if D<=8 else f'outputs/gram_dimension_20261202/D{D:03d}/active_v3/selected.json')
        args=[sys.executable,str(ROOT/'scripts/gram_lowdim_20261204/search.py'),'--D',str(D),'--grid',str(grid),'--rounds',str(rounds),'--workers',str(workers),'--output',str(dest/'candidate.json')]
        if source.exists():args+=['--source',str(source)]
        subprocess.run(args,cwd=ROOT,check=True)
    else:
        mod=load('release_optimizer',ROOT/'scripts/gram128_multistart_20261204/search_recompressed.py')
        mod.OUT=dest
        # The original fixed cache location contains generated files only.
        (ROOT/'outputs/gram_dimension_20261202/D128').mkdir(parents=True,exist_ok=True)
        mod.run(1,rounds=rounds,grid=grid,resume=False)

def build(D):
    dest=ROOT/f'results/build_D{D:03d}';dest.mkdir(parents=True,exist_ok=True)
    if D==128:
        mod=load('release_builder',ROOT/'scripts/gram128_certify_20261205/build.py')
        mod.OUT=dest;mod.build()
    elif D>=16:
        mod=load('release_builder',ROOT/'scripts/gram_highdim_20261204/build.py')
        cap_threads(mod)
        original=json.loads((ROOT/row(D)['certificate']).read_text())
        mod.build(D,dest,grid=original['grid'],margin=original['margin'],cushion=original['cushion'])
    else:
        r=row(D);original=json.loads((ROOT/r['certificate']).read_text())
        from check_data import local
        mod=load('release_builder',ROOT/'scripts/gram_lowdim_20261204/affine_builder_refined.py')
        mod.build(local(original['source']),str(dest/'unpadded.json'),original['grid'],original['margin'],original['cushion'],1)
        if 'curvature_factor' in original:
            from fractions import Fraction
            padding=load('release_padding',ROOT/'scripts/gram_lowdim_20261204/curvature_padding.py')
            padding.inflate(dest/'unpadded.json',dest/'certificate.json',Fraction(original['curvature_factor']))
        else:shutil.copyfile(dest/'unpadded.json',dest/'certificate.json')
    print('Candidate construction only. A new candidate requires complete continuum verification.')

def cap_threads(module):
    # The HPC files requested 48 threads; adapt only the release call site.
    if hasattr(module,'set_num_threads'):
        import numba
        setter=module.set_num_threads
        module.set_num_threads=lambda n:setter(min(n,numba.config.NUMBA_NUM_THREADS))

def evaluate(D):
    if D!=128: raise ValueError('The dense fixed-kernel evaluation entry point is for D=128.')
    mod=load('release_evaluator',ROOT/'scripts/gram128_multistart_20261204/evaluate.py')
    cap_threads(mod)
    dest=ROOT/'results/evaluation_D128';dest.mkdir(parents=True,exist_ok=True)
    source=ROOT/'outputs/gram128_multistart_20261204/continue_affine/evaluation/kernel.json'
    target=dest/'kernel.json'
    if target.exists(): assert target.read_bytes()==source.read_bytes()
    else:shutil.copyfile(source,target)
    mod.refine(target,11520,512,False)

def smoke_optimizer():
    mod=load('release_optimizer_test',ROOT/'scripts/gram128_multistart_20261204/test_matrixfree.py')
    mod.ROOT=ROOT/'results/optimizer_smoke'
    (mod.ROOT/'outputs/gram128_multistart_20261204').mkdir(parents=True,exist_ok=True)
    mod.main()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',default='check',choices=['check','audit','verify','smoke','smoke-optimizer','optimize','evaluate','build'])
    parser.add_argument('--dimension',type=int,choices=[0,1,2,4,8,16,32,64,128])
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--grid',type=int,default=720)
    parser.add_argument('--rounds',type=int,default=200)
    parser.add_argument('--input',help='Alternative certificate for verify')
    parser.add_argument('--output',help='Separate report path for verify')
    a=parser.parse_args();os.chdir(ROOT);(ROOT/'results').mkdir(exist_ok=True)
    if a.workers<1:parser.error('--workers must be positive')
    if (a.input or a.output) and a.action!='verify':parser.error('--input and --output apply to verify only')
    if a.action=='check':
        from check_data import main as check
        check()
    elif a.action=='audit' and a.dimension is None:
        for D in [0,2,4,8,16,32,64,128]:
            subprocess.run([sys.executable,__file__,'audit','--dimension',str(D)],check=True,cwd=ROOT)
    elif a.action=='audit':audit(a.dimension)
    elif a.action in ('verify','smoke'):verify(a.dimension if a.dimension is not None else (2 if a.action=='smoke' else 128),a.workers,a.action=='smoke',a.input,a.output)
    elif a.action=='optimize':optimize(a.dimension if a.dimension is not None else 2,a.grid,a.rounds,a.workers)
    elif a.action=='build':build(a.dimension if a.dimension is not None else 128)
    elif a.action=='evaluate':evaluate(a.dimension if a.dimension is not None else 128)
    elif a.action=='smoke-optimizer':smoke_optimizer()

if __name__=='__main__':main()
