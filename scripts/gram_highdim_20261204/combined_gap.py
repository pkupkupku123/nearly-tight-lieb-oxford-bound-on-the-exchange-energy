"""Exact Taylor bound for the full gap, retaining Hessian cancellation.

This supplements the frozen separated remainder bound. Third derivative
remainder bounds follow from the same exact Fourier moments and elementary
derivatives of h(a)=c*a^3+l*a^4.
"""
import gmpy2 as g
import gmp_backend as base
S=g.mpz(10)**220
ORIGINAL_GAP=base.affine.gap_lower

def qminimum(aa,ab,bb,da,db):
    f=lambda u,v:aa*u*u-2*ab*u*v+bb*v*v
    vals=[g.mpq(0),f(da,0),f(0,db),f(da,db)]
    if aa>0:vals.append(f(min(da,ab*db/aa),db))
    if bb>0:vals.append(f(da,min(db,ab*da/bb)))
    return min(vals)/2

def bound(a,b,c,d,cs,ci,li,cj,lj,beta,terms,moments,always=False):
    original=ORIGINAL_GAP(a,b,c,d,cs,ci,li,cj,lj,beta,terms,moments)
    if original>=0 and not always:return original
    Q=g.mpq;iv=base.kernel.iv;iu=base.kernel.iu;mul=base.arithmetic.imul;add=base.arithmetic.iadd;sub=base.arithmetic.isub
    al,ah,bl,bh=Q(a,cs),Q(b,cs),Q(c,cs),Q(d,cs);x,y=(al+ah)/2,(bl+bh)/2;L=x+y
    val,gt,gu,gtt,gtu,guu,*_=base.kernel.kernel_data(4*x*y/L**2,x*y/L,0,0,0,beta,terms,True)
    ta,tb=iv(4*y*(y-x)/L**3),iv(4*x*(x-y)/L**3);ua,ub=iv(y*y/L**2),iv(x*x/L**2)
    taa,tbb=iv(8*y*(x-2*y)/L**4),iv(8*x*(y-2*x)/L**4);tab=iv(4*(4*x*y-x*x-y*y)/L**4)
    uaa,ubb,uab=iv(-2*y*y/L**3),iv(-2*x*x/L**3),iv(2*x*y/L**3)
    def isum(items):
        total=(0,0)
        for z in items:total=add(total,z)
        return total
    gaa=isum([mul(gtt,mul(ta,ta)),base.kernel.mulq(mul(gtu,mul(ta,ua)),2),mul(guu,mul(ua,ua)),mul(gt,taa),mul(gu,uaa)])
    gbb=isum([mul(gtt,mul(tb,tb)),base.kernel.mulq(mul(gtu,mul(tb,ub)),2),mul(guu,mul(ub,ub)),mul(gt,tbb),mul(gu,ubb)])
    gab=isum([mul(gtt,mul(ta,tb)),mul(gtu,add(mul(ta,ub),mul(tb,ua))),mul(guu,mul(ua,ub)),mul(gt,tab),mul(gu,uab)])
    hi=x**3*(ci+li*x);hj=y**3*(cj+lj*y);hip=3*ci*x*x+4*li*x**3;hjp=3*cj*y*y+4*lj*y**3
    hipp=6*ci*x+12*li*x*x;hjpp=6*cj*y+12*lj*y*y
    value=iv(hi/(2*y**3)+hj/(2*x**3)-1+x+y)[0]-val[1]
    ga=sub(iv(hip/(2*y**3)-3*hj/(2*x**4)+1),add(mul(gt,ta),mul(gu,ua)))
    gb=sub(iv(hjp/(2*x**3)-3*hi/(2*y**4)+1),add(mul(gt,tb),mul(gu,ub)))
    faa=sub(iv(hipp/(2*y**3)+6*hj/x**5),gaa)
    fbb=sub(iv(hjpp/(2*x**3)+6*hi/y**5),gbb)
    fab=sub(iv(-3*hip/(2*y**4)-3*hjp/(2*x**4)),gab)
    da,db=(ah-al)/2,(bh-bl)/2
    quadratic=qminimum(Q(faa[0],S),Q(base.kernel.absiv(fab),S),Q(fbb[0],S),da,db)
    times=base.affine.times;plus=base.affine.plus
    def h_range(c,l,a,b):return times((a**3,b**3),base.affine.linear_range(c,l,a,b))
    def h3(c,l,a,b):return base.affine.linear_range(6*c,24*l,a,b)
    ha,hb=h_range(ci,li,al,ah),h_range(cj,lj,bl,bh)
    hpa,hpb=base.affine.hp_range(ci,li,al,ah,1),base.affine.hp_range(cj,lj,bl,bh,1)
    hppa,hppb=base.affine.hp_range(ci,li,al,ah,2),base.affine.hp_range(cj,lj,bl,bh,2)
    third=[plus(times(h3(ci,li,al,ah),(1/(2*bh**3),1/(2*bl**3))),times(hb,(-30/al**6,-30/ah**6))),
           plus(times(hppa,(-Q(3,2)/bl**4,-Q(3,2)/bh**4)),times(hpb,(6/ah**5,6/al**5))),
           plus(times(hpa,(6/bh**5,6/bl**5)),times(hppb,(-Q(3,2)/al**4,-Q(3,2)/ah**4))),
           plus(times(h3(cj,lj,bl,bh),(1/(2*ah**3),1/(2*al**3))),times(ha,(-30/bl**6,-30/bh**6)))]
    E,D=moments;third_bounds=[]
    for k,(i,j) in enumerate(((3,0),(2,1),(1,2),(0,3))):
        e=base.kernel.sqrt_upper(E[i]*E[j]/(al**(2*i)*bl**(2*j)))
        ar=ah if i==0 else al;br=bh if j==0 else bl
        m=base.kernel.sqrt_upper(beta**2*D[i]*D[j]*ar**(1-2*i)*br**(1-2*j))
        third_bounds.append(min(e,m)+iu(max(abs(z) for z in third[k])))
    r=(third_bounds[0]*da**3+3*third_bounds[1]*da*da*db+3*third_bounds[2]*da*db*db+third_bounds[3]*db**3)/6
    linear=base.kernel.absiv(ga)*da+base.kernel.absiv(gb)*db
    lower=value+g.f_div(quadratic.numerator*S,quadratic.denominator)-g.c_div((linear+r).numerator,(linear+r).denominator)
    return max(original,lower)
