"""Continuous exact verification for h(a)=a^3 times a piecewise affine g(a).

Outside [delta,L], use h=M*a^3 at the origin and h=0 beyond L>=M.
Every acceptance decision uses Fraction or outward-rounded integer intervals.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'gram_dimension_20261202/verification'))
from gram_certificate import derive
from gram_exact_arithmetic import S,up,iadd,isub,imul
from verify_gram_high_precision import iv,iu,absiv,kernel_data,kernel_upper,moments_through_three,refined_hessian
from scalar_exact import pi_bounds,decimal_cube_bounds

def linear_range(c,l,a,b):return min(c+l*a,c+l*b),max(c+l*a,c+l*b)
def times(x,y):
    p=[a*b for a in x for b in y];return min(p),max(p)
def plus(x,y):return x[0]+y[0],x[1]+y[1]
def hp_range(c,l,a,b,order):
    if order==1:return plus(times((3*c,3*c),(a*a,b*b)),times((4*l,4*l),(a**3,b**3)))
    return plus(times((6*c,6*c),(a,b)),times((12*l,12*l),(a*a,b*b)))

def control_remainder(ci,li,cj,lj,al,ah,bl,bh,da,db):
    """Lower Hessian quadratic bound, minimized on the centered rectangle."""
    ha=min(al**3*(ci+li*al),ah**3*(ci+li*ah))
    hb=min(bl**3*(cj+lj*bl),bh**3*(cj+lj*bh))
    aa=times(hp_range(ci,li,al,ah,2),(1/(2*bh**3),1/(2*bl**3)))[0]+6*hb/ah**5
    bb=times(hp_range(cj,lj,bl,bh,2),(1/(2*ah**3),1/(2*al**3)))[0]+6*ha/bh**5
    cross=plus(times(hp_range(ci,li,al,ah,1),(-Q(3,2)/bl**4,-Q(3,2)/bh**4)),
               times(hp_range(cj,lj,bl,bh,1),(-Q(3,2)/al**4,-Q(3,2)/ah**4)))
    ab=max(abs(cross[0]),abs(cross[1]))
    # The minimum of aa*u^2-2*ab*u*v+bb*v^2 is at a corner or edge stationary point.
    f=lambda u,v:aa*u*u-2*ab*u*v+bb*v*v
    values=[Q(0),f(da,0),f(0,db),f(da,db)]
    if aa>0:values.append(f(min(da,ab*db/aa),db))
    if bb>0:values.append(f(da,min(db,ab*da/bb)))
    return iu(max(Q(0),-min(values)/2))

def gap_lower(a,b,c,d,cs,ci,li,cj,lj,beta,terms,moments):
    al,ah,bl,bh=Q(a,cs),Q(b,cs),Q(c,cs),Q(d,cs)
    x,y=(al+ah)/2,(bl+bh)/2;total=x+y
    val,gt,gu,gtt,gtu,guu,*_=kernel_data(4*x*y/total**2,x*y/total,0,0,0,beta,terms,True)
    val=iadd(iv(1-x-y),val)
    ka=iadd((-S,-S),iadd(imul(gt,iv(4*y*(y-x)/total**3)),imul(gu,iv(y*y/total**2))))
    kb=iadd((-S,-S),iadd(imul(gt,iv(4*x*(x-y)/total**3)),imul(gu,iv(x*x/total**2))))
    hi=x**3*(ci+li*x);hj=y**3*(cj+lj*y)
    hip=3*ci*x*x+4*li*x**3;hjp=3*cj*y*y+4*lj*y**3
    value=iv(hi/(2*y**3)+hj/(2*x**3))[0]-val[1]
    ga=isub(iv(hip/(2*y**3)-3*hj/(2*x**4)),ka)
    gb=isub(iv(hjp/(2*x**3)-3*hi/(2*y**4)),kb)
    da,db=(ah-al)/2,(bh-bl)/2
    krem=refined_hessian(x,y,al,ah,bl,bh,gt,gu,gtt,gtu,guu,beta,moments,True)
    hrem=control_remainder(ci,li,cj,lj,al,ah,bl,bh,da,db)
    return value-up(absiv(ga)*iu(da)+absiv(gb)*iu(db),S)-krem-hrem

@lru_cache(maxsize=1)
def prepared(path):
    assert __debug__,'Assertions are part of this verifier'
    raw=Path(path).read_bytes();d=json.loads(raw)
    assert d['format']=='exchange-full-gram-affine-g-v1'
    beta,terms,M=derive(d['factors'],d['specs'])
    moments=moments_through_three(d['factors'],d['specs'])
    assert M==1+moments[0][0] and beta==Q(d['beta']) and M==Q(d['tail_bound'])
    assert terms==[(t['p'],t['k'],Q(t['coefficient'])) for t in d['terms']]
    cs,gs=d['coordinate_scale'],d['g_scale'];e,g=d['edges'],d['g_values']
    assert type(cs) is int and cs>0 and type(gs) is int and gs>0
    assert len(e)==len(g) and len(e)>1
    assert all(type(a) is int and a>0 for a in e)
    assert all(type(a) is int and a>=0 for a in g)
    assert all(a<b for a,b in zip(e,e[1:]))
    nodes=list(map(lambda a:Q(a,cs),e));gg=[Q(a,gs) for a in g]
    h=[a**3*b for a,b in zip(nodes,gg)]
    delta=nodes[0];assert nodes[-1]>=M
    assert min(h)>=2*M*delta**3
    slopes=[(v-u)/(b-a) for a,b,u,v in zip(nodes,nodes[1:],gg,gg[1:])]
    intercepts=[u-l*a for u,l,a in zip(gg,slopes,nodes)]
    integral=M*delta**2/2
    integral+=sum(((b-a)*((2*a+b)*u+(a+2*b)*v)/6 for a,b,u,v in zip(nodes,nodes[1:],gg,gg[1:])),Q(0))
    assert integral==Q(d['integral'])
    piu=pi_bounds()[1];assert Q(d['claimed_constant'])**3>=Q(27,2)*piu*integral
    return d,beta,terms,M,moments,h,intercepts,slopes,hashlib.sha256(raw).hexdigest()

def verify_range(job):
    path,start,stop=job;beg=time.monotonic()
    d,beta,terms,M,moments,h,intercepts,slopes,sha=prepared(path)
    e=d['edges'];cs=d['coordinate_scale'];n=len(e)-1
    assert 0<=start<stop<=n
    @lru_cache(maxsize=None)
    def minimum(l,r):return min(h[l:r+1])
    pending=[(start,stop,0,n)];blocks=leaves=splits=0
    while pending:
        l,r,s,t=pending.pop()
        if l>=t:continue
        blocks+=1;a,b,c,f=e[l],e[r],e[s],e[t]
        ku=kernel_upper(a,b,c,f,cs,beta,terms,M,moments)
        if ku<=0 or iv(minimum(l,r)/(2*Q(f,cs)**3)+minimum(s,t)/(2*Q(b,cs)**3))[0]>=ku:continue
        if r-l>1 or t-s>1:
            if r-l>=t-s:
                m=(l+r)//2;pending.extend([(l,m,s,t),(m,r,s,t)])
            else:
                m=(s+t)//2;pending.extend([(l,r,s,m),(l,r,m,t)])
            continue
        leaves+=1;rects=[(a,b,c,f,0)]
        while rects:
            aa,bb,cc,dd,depth=rects.pop()
            if gap_lower(aa,bb,cc,dd,cs,intercepts[l],slopes[l],intercepts[s],slopes[s],beta,terms,moments)>=0:continue
            if depth>=48 or (bb-aa<=1 and dd-cc<=1):
                raise RuntimeError(json.dumps(dict(status='UNRESOLVED',cell=[l,s],rectangle=[aa,bb,cc,dd],depth=depth)))
            splits+=1
            if bb-aa>=dd-cc and bb-aa>1:
                m=(aa+bb)//2;rects.extend([(aa,m,cc,dd,depth+1),(m,bb,cc,dd,depth+1)])
            else:
                m=(cc+dd)//2;rects.extend([(aa,bb,cc,m,depth+1),(aa,bb,m,dd,depth+1)])
    return dict(status='PASS_SHARD',start=start,stop=stop,certificate_sha256=sha,
                claimed_constant=d['claimed_constant'],integral=d['integral'],blocks=blocks,leaves=leaves,subdivisions=splits,seconds=time.monotonic()-beg)

def run(path,output,workers=48,chunk=16):
    start=time.monotonic();data=prepared(path);n=len(data[0]['edges'])-1
    folder=Path(output).with_suffix('.shards');folder.mkdir(parents=True,exist_ok=True)
    tasks=[];reports=[]
    for i in range(0,n,chunk):
        end=min(n,i+chunk);p=folder/f'{i:06d}_{end:06d}.json'
        if p.exists():
            r=json.loads(p.read_text());assert r['certificate_sha256']==data[-1] and r['start']==i and r['stop']==end and r['status']=='PASS_SHARD';reports.append(r)
        else:tasks.append((path,i,end))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(verify_range,j):j for j in tasks}
        for f in as_completed(futures):
            r=f.result();reports.append(r)
            (folder/f"{r['start']:06d}_{r['stop']:06d}.json").write_text(json.dumps(r,indent=2)+'\n')
            print(json.dumps(dict(event='verified_range',**r)),flush=True)
    reports.sort(key=lambda r:r['start']);cursor=0
    for r in reports:
        assert r['start']==cursor and r['status']=='PASS_SHARD' and r['certificate_sha256']==data[-1]
        cursor=r['stop']
    assert cursor==n
    report=dict(status='PASS_CONTINUOUS_EXACT_VERIFICATION',certificate_sha256=data[-1],
                claimed_constant=data[0]['claimed_constant'],integral=data[0]['integral'],intervals=n,shards=len(reports),
                seconds=time.monotonic()-start,verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                blocks=sum(r['blocks'] for r in reports),leaves=sum(r['leaves'] for r in reports),subdivisions=sum(r['subdivisions'] for r in reports))
    Path(output).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('certificate');p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=48);p.add_argument('--chunk',type=int,default=16);a=p.parse_args()
    run(a.certificate,a.output,a.workers,a.chunk)
