"""Freeze the winning rational kernel and finely padded affine control."""
import hashlib,json,math,sys
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/gram128_certify_20261205'
sys.path.insert(0,str(ROOT/'scripts/gram_lowdim_20261204'))
from scalar_exact import pi_bounds,decimal_cube_bounds,ceiling
from curvature_padding import inflate

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def build():
    source=ROOT/'outputs/gram128_multistart_20261204/continue_affine/evaluation/kernel.json'
    control=source.parent/'grid11520/result.json';src=json.loads(source.read_text());r=json.loads(control.read_text())
    assert sha(source)=='0a568d87f468c1856560f19baca4d280e9a5e67c30bb833fe139b3b1f65b5596'
    assert r['kernel_sha256']==sha(source) and r['solver']['full_grid_max_violation']<=2e-8
    folder=OUT/'affine_v2';folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/'certificate.json').exists(),'Do not overwrite a frozen certificate.'
    cs=r['coordinate_scale'];gs=10**30;edges=r['edges'];nodes=np.asarray(edges)/cs
    M=Q(src['tail_bound']);margin=5e-7;cushion=5e-8
    g=np.asarray(r['control_h'])/nodes**3;floor=2*float(M)*nodes[0]**3
    g=g*(1+margin)+cushion*np.minimum(1,nodes**-3)*(nodes<=1.5)+floor/nodes**3
    x=[Q(a,cs) for a in edges]
    gi=[max(math.ceil(float(v)*gs),int(ceiling(2*M*x[0]**3/a**3*gs))) for a,v in zip(x,g)]
    gg=[Q(a,gs) for a in gi]
    integral=M*x[0]**2/2+sum(((b-a)*((2*a+b)*u+(a+2*b)*v)/6 for a,b,u,v in zip(x,x[1:],gg,gg[1:])),Q(0))
    cube=Q(27,2)*pi_bounds()[1]*integral;claim=decimal_cube_bounds(cube,cube,9)[1]
    d=dict(format='exchange-full-gram-affine-g-v1',status='UNVERIFIED',D=128,
           **{k:src[k] for k in ('beta','tail_bound','specs','factors','terms')},
           coordinate_scale=cs,g_scale=gs,edges=edges,g_values=gi,integral=str(integral),claimed_constant=str(claim),constant_approx=float(claim),
           nodal_constant=r['constant'],source=source.relative_to(ROOT).as_posix(),source_sha256=sha(source),
           numerical_control_source=control.relative_to(ROOT).as_posix(),numerical_control_sha256=sha(control),
           gram_policy='EXACTLY_IDENTICAL_TO_MULTISTART_WINNING_RATIONAL_FACTORS',grid=11520,margin=margin,cushion=cushion,
           allocation_solver=r['solver'],builder_sha256=sha(Path(__file__)))
    unpadded=folder/'unpadded_candidate.json';unpadded.write_text(json.dumps(d,indent=2)+'\n')
    final=inflate(unpadded,folder/'certificate.json',Q(1,4))
    report=dict(status='CANDIDATE_AWAITING_CONTINUOUS_PROOF',D=128,nodes=len(edges),numerical=r['constant'],
                candidate_claim=final['constant_approx'],candidate_gap=final['constant_approx']-r['constant'],
                margin=margin,cushion=cushion,curvature_factor='1/4',decimal_places=220,
                source_sha256=sha(source),certificate_sha256=sha(folder/'certificate.json'),max_concurrent_nodes=4)
    (OUT/'protocol.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':build()
