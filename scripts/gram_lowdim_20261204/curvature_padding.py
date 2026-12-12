"""Construct a new candidate by local discrete-curvature padding.

Padding is a discovery heuristic, not a feasibility theorem. The unchanged
affine verifier must prove every rectangle for the resulting rational control.
"""
import argparse,hashlib,json
from pathlib import Path
from fractions import Fraction as Q
from scalar_exact import ceiling,pi_bounds,decimal_cube_bounds

def inflate(source,output,factor=Q(1,2)):
    source=Path(source);raw=source.read_bytes();d=json.loads(raw)
    x=[Q(a,d['coordinate_scale']) for a in d['edges']]
    g=[Q(a,d['g_scale']) for a in d['g_values']];dx=[b-a for a,b in zip(x,x[1:])]
    slope=[(b-a)/h for a,b,h in zip(g,g[1:],dx)]
    curv=[Q(0)]+[2*abs(v-u)/(h+k) for u,v,h,k in zip(slope,slope[1:],dx,dx[1:])]+[Q(0)]
    curv[0]=curv[1];curv[-1]=curv[-2]
    padding=[]
    for j in range(len(g)):
        c=max(curv[max(0,j-1):min(len(g),j+2)])
        h=max(dx[max(0,j-1):min(len(dx),j+1)])
        padding.append(ceiling(factor*c*h*h*d['g_scale']))
    d['g_values']=[v+w for v,w in zip(d['g_values'],padding)]
    gg=[Q(a,d['g_scale']) for a in d['g_values']]
    integral=Q(d['tail_bound'])*x[0]**2/2+sum(((b-a)*((2*a+b)*u+(a+2*b)*v)/6 for a,b,u,v in zip(x,x[1:],gg,gg[1:])),Q(0))
    cube=Q(27,2)*pi_bounds()[1]*integral
    claim=decimal_cube_bounds(cube,cube,9)[1]
    d.update(integral=str(integral),claimed_constant=str(claim),constant_approx=float(claim),
             parent_certificate=str(source),parent_certificate_sha256=hashlib.sha256(raw).hexdigest(),
             curvature_factor=str(factor),curvature_padding_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(output).write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps(dict(event='curvature_padded',D=d['D'],constant=d['constant_approx'],parent_constant=json.loads(raw)['constant_approx'])),flush=True)
    return d

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--output',required=True);a=p.parse_args();inflate(a.source,a.output)
