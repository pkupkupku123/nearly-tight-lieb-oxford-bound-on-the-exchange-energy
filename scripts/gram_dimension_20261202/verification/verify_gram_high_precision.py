"""Exact integer verification of collected, signed, same-scale Gram kernels.

The PSD property is proved by rational nonnegative rank-one factors. The
collected rational terms are rederived, rather than trusted from the builder.
No floating-point acceptance decisions are made.
"""
import argparse, hashlib, json, sys, time, math
from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'general_rank_exchange_20261127'))
from gram_exact_arithmetic import S,up,imul,iadd,isub,cmul,cpow,positive_power,t_bounds
from gram_certificate import derive,derivative_moments


def iv(q):
    q=Q(q);return q.numerator*S//q.denominator,up(q.numerator*S,q.denominator)


def iu(q):return iv(q)[1]
def mulq(x,q):return imul(x,iv(q))
def absiv(x):return max(abs(x[0]),abs(x[1]))


@lru_cache(maxsize=8)
def prepared_point_terms(beta,terms):
    groups={}
    for p,k,c in terms:
        groups.setdefault(p,[]).append((k,iv(c),iv(c*k),iv(c*k*(k-1))))
    return [(p,entries,iv(p*beta),iv(-p*(p+1)*beta**2)) for p,entries in sorted(groups.items())]


def kernel_data(t,u,tl,tu,ul,beta,terms,only_point=False):
    """Point value/gradient intervals and rectangle Hessian absolute bounds."""
    if not terms:
        return ((0,0),)*6+(0,0)
    z=beta*u;zr,zs=z.numerator,z.denominator;den=zs*zs+zr*zr
    v=((S*zs*zs//den,up(S*zs*zs,den)),(S*zs*zr//den,up(S*zs*zr,den)))
    if only_point:
        pp=prepared_point_terms(beta,tuple(terms))
        vp=[((S,S),(0,0))]
        for j in range(max(p for p,*_ in pp)+2):vp.append(cmul(vp[-1],v))
        T=iv(t);tps=[(S,S)]
        for j in range(max(k for p,entries,*_ in pp for k,*_ in entries)):tps.append(imul(tps[-1],T))
        value=gt=gu=gtt=gtu=guu=(0,0)
        for p,entries,pb,ppbb in pp:
            pol=dpol=ddpol=(0,0)
            for k,c,ck,ckk in entries:
                pol=iadd(pol,imul(tps[k],c))
                dpol=iadd(dpol,imul(tps[k-1],ck))
                ddpol=iadd(ddpol,imul(tps[k-2],ckk))
            fu=imul(vp[p+1][0],pb);fuu=imul(vp[p+2][1],ppbb)
            value=iadd(value,imul(pol,vp[p][1]))
            gt=iadd(gt,imul(dpol,vp[p][1]))
            gu=iadd(gu,imul(pol,fu))
            gtt=iadd(gtt,imul(ddpol,vp[p][1]))
            gtu=iadd(gtu,imul(dpol,fu))
            guu=iadd(guu,imul(pol,fuu))
        return value,gt,gu,gtt,gtu,guu,0,0
    vp={p:cpow(v,p) for p in {p for p,k,c in terms}|{p+1 for p,k,c in terms}}
    T=iv(t);tps={k:(positive_power(T[0],k,False),positive_power(T[1],k,True))
        for k in {k for p,k,c in terms}|{k-1 for p,k,c in terms}}
    zl=beta.numerator*ul//beta.denominator
    rec=up(S**3,S*S+zl*zl)
    rps={p:positive_power(rec,p,True) for p in {p//2 for p,k,c in terms}|
        {(p+1)//2 for p,k,c in terms}|{(p+2)//2 for p,k,c in terms}}
    tus={k:positive_power(tu,k,True) for k in {k for p,k,c in terms}|
        {k-1 for p,k,c in terms}|{k-2 for p,k,c in terms}}
    value=gt=gu=(0,0);htt=htu=huu=gtabs=guabs=0
    for p,k,c in terms:
        value=iadd(value,mulq(imul(tps[k],vp[p][1]),c))
        gt=iadd(gt,mulq(imul(tps[k-1],vp[p][1]),c*k))
        gu=iadd(gu,mulq(imul(tps[k],vp[p+1][0]),c*p*beta))
        ac=abs(c)
        gtabs+=iu(ac*k*Q(tus[k-1]*rps[p//2],S*S))
        guabs+=iu(ac*p*beta*Q(tus[k]*rps[(p+1)//2],S*S))
        htt+=iu(ac*k*(k-1)*Q(tus[k-2]*rps[p//2],S*S))
        htu+=iu(ac*k*p*beta*Q(tus[k-1]*rps[(p+1)//2],S*S))
        huu+=iu(ac*p*(p+1)*beta**2*Q(tus[k]*rps[(p+2)//2],S*S))
    return value,gt,gu,htt,htu,huu,gtabs,guabs


def sqrt_upper(q):
    q=Q(q);assert q>=0
    n=math.isqrt(q.numerator*S*S//q.denominator)
    if n*n*q.denominator<q.numerator*S*S:n+=1
    return n


def moment_hessian(al,ah,bl,bh,beta,moments):
    E,D=moments
    aa=min(sqrt_upper(E[0]*E[2]/al**4),sqrt_upper(beta**2*D[0]*D[2]*bh/al**3))
    bb=min(sqrt_upper(E[0]*E[2]/bl**4),sqrt_upper(beta**2*D[0]*D[2]*ah/bl**3))
    ab=min(iu(E[1]/(al*bl)),sqrt_upper(beta**2*D[1]**2/(al*bl)))
    return aa,ab,bb


def moments_through_three(factors,specs):
    totals=[[Q(0)]*4 for _ in range(2)]
    for row in factors:
        pol={m:Q(v) for (_,m),v in zip(specs,row['vector'])}
        for j in range(4):
            for measure in range(2):
                val=sum((a*b*Q(math.factorial(i+k+measure+1),2**(i+k+measure+2))
                    for i,a in pol.items() for k,b in pol.items()),Q(0))
                assert val>=0
                totals[measure][j]+=Q(row['weight'])*val
            next_pol={}
            for m,v in pol.items():
                next_pol[m]=next_pol.get(m,Q(0))+(j+1+m)*v
                next_pol[m+1]=next_pol.get(m+1,Q(0))-v
            pol=next_pol
    return totals


def refined_hessian(x,y,al,ah,bl,bh,gt,gu,gtt,gtu,guu,beta,moments,remainder=False):
    L=x+y
    ta,tb=iv(4*y*(y-x)/L**3),iv(4*x*(x-y)/L**3)
    ua,ub=iv(y*y/L**2),iv(x*x/L**2)
    taa,tbb=iv(8*y*(x-2*y)/L**4),iv(8*x*(y-2*x)/L**4)
    tab=iv(4*(4*x*y-x*x-y*y)/L**4)
    uaa,ubb,uab=iv(-2*y*y/L**3),iv(-2*x*x/L**3),iv(2*x*y/L**3)
    def isum(items):
        out=(0,0)
        for v in items:out=iadd(out,v)
        return out
    aa=isum([imul(gtt,imul(ta,ta)),mulq(imul(gtu,imul(ta,ua)),2),
        imul(guu,imul(ua,ua)),imul(gt,taa),imul(gu,uaa)])
    bb=isum([imul(gtt,imul(tb,tb)),mulq(imul(gtu,imul(tb,ub)),2),
        imul(guu,imul(ub,ub)),imul(gt,tbb),imul(gu,ubb)])
    ab=isum([imul(gtt,imul(ta,tb)),imul(gtu,iadd(imul(ta,ub),imul(tb,ua))),
        imul(guu,imul(ua,ub)),imul(gt,tab),imul(gu,uab)])
    E,D=moments
    def order_bound(i,j):
        e=sqrt_upper(E[i]*E[j]/(al**(2*i)*bl**(2*j)))
        ar=ah if i==0 else al;br=bh if j==0 else bl
        d=sqrt_upper(beta**2*D[i]*D[j]*ar**(1-2*i)*br**(1-2*j))
        return min(e,d)
    aaa,aab,abb,bbb=[order_bound(i,3-i) for i in (3,2,1,0)]
    da=iu(max(x-al,ah-x));db=iu(max(y-bl,bh-y))
    old=moment_hessian(al,ah,bl,bh,beta,moments)
    if remainder:
        old_rem=up(old[0]*da*da+2*old[1]*da*db+old[2]*db*db,2*S*S)
        second=up(max(0,aa[1])*da*da+2*absiv(ab)*da*db+max(0,bb[1])*db*db,2*S*S)
        third=up(aaa*da**3+3*aab*da*da*db+3*abb*da*db*db+bbb*db**3,6*S**3)
        return min(old_rem,second+third)
    return (min(old[0],max(0,aa[1]+up(aaa*da+aab*db,S))),
        min(old[1],absiv(ab)+up(aab*da+abb*db,S)),
        min(old[2],max(0,bb[1]+up(abb*da+bbb*db,S))))


def kernel_upper(a,b,c,d,cs,beta,terms,M,moments=None):
    if Q(a+c,cs)>=M:return 0
    if moments is not None:
        x,y=Q((a+b)//2,cs),Q((c+d)//2,cs);total=x+y
        val,gt,gu,gtt,gtu,guu,*_=kernel_data(4*x*y/total**2,x*y/total,0,0,0,beta,terms,True)
        val=iadd(iv(1-x-y),val)
        ga=iadd((-S,-S),iadd(imul(gt,iv(4*y*(y-x)/total**3)),imul(gu,iv(y*y/total**2))))
        gb=iadd((-S,-S),iadd(imul(gt,iv(4*x*(x-y)/total**3)),imul(gu,iv(x*x/total**2))))
        al,ah,bl,bh=Q(a,cs),Q(b,cs),Q(c,cs),Q(d,cs)
        da=iu(max(x-al,ah-x));db=iu(max(y-bl,bh-y))
        rem=refined_hessian(x,y,al,ah,bl,bh,gt,gu,gtt,gtu,guu,beta,moments,True)
        return min(iu(M-al-bl),val[1]+up(absiv(ga)*da+absiv(gb)*db,S)
            +rem)
    tl,tu=t_bounds(a,b,c,d)
    ul=a*c*S//(cs*(a+c));uu=up(b*d*S,cs*(b+d))
    t=(tl+tu)//2;u=(ul+uu)//2;dt=max(t-tl,tu-t);du=max(u-ul,uu-u)
    val,gt,gu,htt,htu,huu,_,_=kernel_data(Q(t,S),Q(u,S),tl,tu,ul,beta,terms)
    val=iadd(val,(S-up(4*u*S,t),S-4*u*S//t))
    gt=iadd(gt,(4*u*S*S//(t*t),up(4*u*S*S,t*t)))
    gu=iadd(gu,(-up(4*S*S,t),-(4*S*S//t)))
    htu+=up(4*S**3,tl*tl)
    return val[1]+up(absiv(gt)*dt+absiv(gu)*du,S)+up(htt*dt*dt+2*htu*dt*du+huu*du*du,2*S*S)


def gap_lower(a,b,c,d,cs,hi,hj,hs,beta,terms,moments=None):
    x,y=Q((a+b)//2,cs),Q((c+d)//2,cs);total=x+y
    tp,u=4*x*y/total**2,x*y/total
    tl,tu=t_bounds(a,b,c,d);ul=a*c*S//(cs*(a+c))
    val,gt,gu,htt,htu,huu,gtabs,guabs=kernel_data(tp,u,tl,tu,ul,beta,terms,moments is not None)
    val=iadd(iv(1-x-y),val)
    Ua,Ub=iv(y*y/total**2),iv(x*x/total**2)
    Ta,Tb=iv(4*y*(y-x)/total**3),iv(4*x*(x-y)/total**3)
    ka=iadd((-S,-S),iadd(imul(gt,Ta),imul(gu,Ua)))
    kb=iadd((-S,-S),iadd(imul(gt,Tb),imul(gu,Ub)))
    hiq,hjq=Q(hi,hs),Q(hj,hs)
    value=iv(hiq/(2*y**3)+hjq/(2*x**3))[0]-val[1]
    ga=isub(iv(-3*hjq/(2*x**4)),ka);gb=isub(iv(-3*hiq/(2*y**4)),kb)
    da=iu(max(x-Q(a,cs),Q(b,cs)-x));db=iu(max(y-Q(c,cs),Q(d,cs)-y))
    al,ah,bl,bh=Q(a,cs),Q(b,cs),Q(c,cs),Q(d,cs);L=al+bl
    if moments is not None:
        rem=refined_hessian(x,y,al,ah,bl,bh,gt,gu,htt,htu,huu,beta,moments,True)
        return value-up(absiv(ga)*da+absiv(gb)*db,S)-rem
    D=max(abs(bh-al),abs(ah-bl))
    ta=iu(min(4/L,4*bh*D/L**3));tb=iu(min(4/L,4*ah*D/L**3))
    ua=iu(min(Q(1),bh**2/L**2));ub=iu(min(Q(1),ah**2/L**2))
    taa=iu(min(16/L**2,8*bh*max(abs(al-2*bh),abs(ah-2*bl))/L**4))
    tbb=iu(min(16/L**2,8*ah*max(abs(bl-2*ah),abs(bh-2*al))/L**4))
    tab=iu(4/L**2);uaa=iu(min(2/L,2*bh**2/L**3))
    ubb=iu(min(2/L,2*ah**2/L**3));uab=iu(min(1/(2*L),2*ah*bh/L**3))
    maa=up(htt*ta*ta+2*htu*ta*ua+huu*ua*ua,S*S)+up(gtabs*taa+guabs*uaa,S)
    mbb=up(htt*tb*tb+2*htu*tb*ub+huu*ub*ub,S*S)+up(gtabs*tbb+guabs*ubb,S)
    mab=up(htt*ta*tb+htu*(ta*ub+tb*ua)+huu*ua*ub,S*S)+up(gtabs*tab+guabs*uab,S)
    return value-up(absiv(ga)*da+absiv(gb)*db,S)-up(maa*da*da+2*mab*da*db+mbb*db*db,2*S*S)


def verify(path, output=None, max_blocks=None):
    assert __debug__
    started=time.monotonic();raw=Path(path).read_bytes();dc=json.loads(raw)
    assert dc['format']=='exchange-full-gram-same-scale-step-v1'
    beta,terms,M=derive(dc['factors'],dc['specs'])
    moments=moments_through_three(dc['factors'],dc['specs'])
    assert M==1+moments[0][0]
    assert beta==Q(dc['beta']) and M==Q(dc['tail_bound'])
    assert terms==[(row['p'],row['k'],Q(row['coefficient'])) for row in dc['terms']]
    cs,hs=dc['coordinate_scale'],dc['allocation_scale'];edges,h=dc['edges'],dc['allocation']
    assert type(cs) is int and cs>0 and type(hs) is int and hs>0
    assert len(edges)==len(h)+1 and h
    assert all(type(x) is int and x>0 for x in edges)
    assert all(type(x) is int and x>=0 for x in h)
    assert all(a<b for a,b in zip(edges,edges[1:]))
    delta=Q(edges[0],cs)
    assert Q(edges[-1],cs)>=M and Q(min(h),hs)>=2*M*delta**3
    @lru_cache(maxsize=None)
    def minimum(l,r):return min(h[l:r])
    def suff(hi,hj,b,d,ku):
        return ku<=0 or hi*cs**3*S//(hs*d**3)+hj*cs**3*S//(hs*b**3)>=2*ku
    n=len(h);pending=[(0,n,0,n)];blocks=leaves=subdivisions=0;last=started
    while pending:
        l,r,s,t=pending.pop()
        if l>=t:continue
        a,b,c,d=edges[l],edges[r],edges[s],edges[t]
        ku=kernel_upper(a,b,c,d,cs,beta,terms,M,moments);blocks+=1
        if not suff(minimum(l,r),minimum(s,t),b,d,ku):
            if r-l==1 and t-s==1:
                leaves+=1;small=[(a,b,c,d,0)]
                while small:
                    aa,bb,cc,dd,depth=small.pop();subdivisions+=1
                    if gap_lower(aa,bb,cc,dd,cs,h[l],h[s],hs,beta,terms,moments)>=0:continue
                    if depth>=64 or (bb-aa<=1 and dd-cc<=1):
                        raise AssertionError(f'Unresolved rectangle {l,s,aa,bb,cc,dd,depth}')
                    if (bb-aa)*cc>=(dd-cc)*aa and bb-aa>1:
                        mid=(aa+bb)//2;small.extend([(aa,mid,cc,dd,depth+1),(mid,bb,cc,dd,depth+1)])
                    else:
                        mid=(cc+dd)//2;small.extend([(aa,bb,cc,mid,depth+1),(aa,bb,mid,dd,depth+1)])
            elif r-l>=t-s:
                mid=(l+r)//2;pending.extend([(l,mid,s,t),(mid,r,s,t)])
            else:
                mid=(s+t)//2;pending.extend([(l,r,s,mid),(l,r,mid,t)])
        if time.monotonic()-last>20:
            print(json.dumps(dict(event='verifying',blocks=blocks,leaves=leaves,subdivisions=subdivisions,
                pending=len(pending),seconds=time.monotonic()-started)),flush=True);last=time.monotonic()
        if max_blocks and blocks>=max_blocks:
            return dict(status='INCOMPLETE_PROFILING_ONLY',blocks=blocks,leaves=leaves,
                subdivisions=subdivisions,seconds=time.monotonic()-started)
    unit=10**24
    integral=M*delta**2/2+Q(sum(up(v*cs*(b-a)*unit,hs*a*b) for a,b,v in zip(edges,edges[1:],h)),unit)
    atan5=sum((Q((-1)**j,(2*j+1)*5**(2*j+1)) for j in range(5)),Q(0))
    assert 16*atan5-4*(Q(1,239)-Q(1,3*239**3))<Q(355,113)
    cube=Q(27,2)*Q(355,113)*integral;claim=Q(dc['claimed_constant'])
    assert claim>0 and cube<=claim**3
    out=dict(status='PASS',claim=str(claim),constant_upper_approx=float(cube)**(1/3),
        integral_upper_exact=str(integral),blocks=blocks,leaves=leaves,subdivisions=subdivisions,
        seconds=time.monotonic()-started,certificate_sha256=hashlib.sha256(raw).hexdigest(),
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        derivation_sha256=hashlib.sha256(Path(__file__).with_name('gram_certificate.py').read_bytes()).hexdigest(),
        arithmetic_sha256=hashlib.sha256(Path(__file__).with_name('gram_exact_arithmetic.py').read_bytes()).hexdigest())
    if output:Path(output).write_text(json.dumps(out,indent=2))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('certificate');p.add_argument('--output')
    p.add_argument('--max-blocks',type=int);a=p.parse_args()
    print(json.dumps(verify(a.certificate,a.output,a.max_blocks),indent=2),flush=True)
