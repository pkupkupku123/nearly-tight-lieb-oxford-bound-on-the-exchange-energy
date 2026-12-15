// Continuous GitHub-witness verification. Only signed integer arithmetic
// affects the proof. This executable only accepts the private pipe of certify.py.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>
using std::vector;
using std::min;
using std::max;
using i64=int64_t;
using wide=__int128_t;
constexpr int Q=22;
static int B;
constexpr i64 GRID=i64(1)<<Q;
static int F;
static i64 ONE;
constexpr wide MAXCHEB=wide(1)<<123;
[[noreturn]] static void fail(const char* msg){
    std::cerr<<"Verification aborted: "<<msg<<"\n"; std::exit(2);
}
static void need(bool ok,const char* s){if(!ok)fail(s);}
static wide absw(wide a){return a<0?-a:a;}
static i64 checked(wide a){
    if(a<=-(wide(1)<<61)||a>=(wide(1)<<61))fail("fixed point range");
    return i64(a);
}
static wide getnum(){
    std::string s;
    if(!(std::cin>>s))fail("short pipe");
    bool neg=s[0]=='-';
    wide x=0;
    for(size_t i=neg;i<s.size();++i){
        need('0'<=s[i]&&s[i]<='9',"integer expected");
        x=x*10+(s[i]-'0');
        need(x<MAXCHEB,"coefficient size");
    }
    return neg?-x:x;
}
struct Patch { i64 c,h; }; // z = (c + h*s)/GRID
struct Table {
    int last=0;
    int shift=0;
    i64 err=0;
    vector<int> used;
    vector<i64> coef;
};
int n,l,p,nx,ny;
vector<Patch> px,py;
vector<Table> tiles;
wide pre_error;
vector<wide> coeff;
static void read_axis(vector<Patch>& a,int m){
    a.resize(m);
    i64 last=-GRID;
    for(auto& v:a){
        std::cin>>v.c>>v.h;
        need(-GRID<=v.c&&v.c<=GRID&&v.h>0&&v.h<=GRID&&
             v.c-v.h<=last,"bad cover");
        last=max(last,v.c+v.h);
    }
    need(last>=GRID,"end cover");
}
// Clenshaw recurrence in the truncated local power series ring.
// Each stage uses exactly one downward shift per retained coefficient.
// Split input coefficients before multiplying. The high parts contribute
// <2^125 in magnitude and the low-part dot product fits in 46 bits.
// On GCC/Clang signed >> is an arithmetic right shift.
static vector<wide> translate(const wide* a,int count,int stride,Patch z,bool T){
    vector<wide> cur(n),prev(n);
    for(int j=count-1;j>=0;--j){
        int s=Q-1+int(T&&j==0);
        wide left=0;
        for(int k=0;k<n;++k){
            i64 mask=(i64(1)<<s)-1;
            i64 rem=z.c*i64(cur[k]&mask)+z.h*i64(left&mask);
            wide t=z.c*(cur[k]>>s)+z.h*(left>>s)+(rem>>s)-prev[k];
            if(!k)t+=a[j*stride];
            if(t<=-MAXCHEB||t>=MAXCHEB)fail("Clenshaw range");
            prev[k]=t;
            left=cur[k];
        }
        cur.swap(prev);
    }
    return cur;
}
static void make_tile(Table& tab,const vector<wide>& z,Patch x){
    vector<wide> raw(n*n);
    wide norm=0;
    for(int j=0;j<n;++j){
        auto row=translate(&z[j*l],l,1,x,true);
        for(int i=0;i<n;++i){
            norm+=absw(row[i]);
            need(norm<(wide(1)<<125),"power series norm");
            raw[i*n+j]=row[i];
        }
    }
    // Lower the precision locally only when needed for int64 Horner.
    int sh=B-F;
    while((norm>>sh)>=(wide(1)<<58))++sh;
    need(sh<=B-14,"power series too large");
    tab.shift=sh-(B-F);
    tab.used.assign(n,0);
    tab.coef.resize(n*n);
    wide err=pre_error;
    for(int i=0;i<n;++i){
        for(int j=0;j<n;++j){
            wide v=raw[i*n+j];
            i64 w=checked((v+(wide(1)<<(sh-1)))>>sh);
            tab.coef[i*n+j]=w;
            if(w){tab.used[i]=j+1;tab.last=i+1;}
            err+=absw(v-wide(w)*(wide(1)<<sh));
        }
    }
    tab.err=checked((err+(wide(1)<<sh)-1)>>sh);
}
static void build(){
    tiles.resize(nx*ny);
    #pragma omp parallel for schedule(dynamic)
    for(int j=0;j<ny;++j){
        vector<wide> z(n*l);
        for(int i=0;i<l;++i){
            auto row=translate(&coeff[i*p],p,1,py[j],false);
            for(int k=0;k<n;++k)z[k*l+i]=row[k];
        }
        for(int i=0;i<nx;++i)make_tile(tiles[i*ny+j],z,px[i]);
    }
}
static i64 ab(i64 x){return x<0?-x:x;}
// A denotes (v + a*t + b*u +/- e)/2^F, |t|,|u|<=1.
// For power-series coefficients and their accumulators the same integers
// can also carry an additional common scale 2^shift.
template<int Prec> struct Form {
    i64 v,a,b,e;
    Form(wide V=0,wide X=0,wide Y=0,wide E=0):
      v(checked(V)),a(checked(X)),b(checked(Y)),e(checked(E)){
        if(e<0)fail("negative radius");
    }
    i64 rad()const{return ab(a)+ab(b)+e;}
    i64 norm()const{return ab(v)+rad();}
    i64 lo()const{return v-rad();}
    Form operator+(const Form& o) const {return {v+o.v,a+o.a,b+o.b,e+o.e};}
    Form operator-(const Form& o) const {return {v-o.v,a-o.a,b-o.b,e+o.e};}
    Form operator*(const Form& o) const {
        // Terms of degree >=2 and the two products of a center and
        // a remainder are bounded in l1. Three last-bit losses suffice.
        wide r=wide(rad())*o.rad()+wide(ab(v))*o.e+wide(ab(o.v))*e;
        return {wide(v)*o.v>>(Prec?Prec:F),(wide(v)*o.a+wide(o.v)*a)>>(Prec?Prec:F),
                (wide(v)*o.b+wide(o.v)*b)>>(Prec?Prec:F),(r>>(Prec?Prec:F))+4};
    }
    Form twice()const{return *this+*this;}
    Form down(int s)const{
        if(s==0)return *this;
        return {v>>s,a>>s,b>>s,(e>>s)+4};
    }
};
using A=Form<0>;
// A higher precision for the normalized arguments. In particular, 1-b
// may be very small close to the layer containing most of the objective.
constexpr int HIGH=56;
constexpr i64 UNIT=i64(1)<<HIGH;
using H=Form<HIGH>;
static const H unit(UNIT);
static A one;
static A reciprocal(A v){
    // 1/(v0+d) = (1/v0)*(1-d/v0 + (d/v0)^2/(1+d/v0)).
    need(v.v>=ONE/2&&v.lo()>0,"reciprocal");
    A a(wide(ONE)*ONE/v.v,0,0,1);
    A h=a*A(0,v.a,v.b,v.e);
    i64 r=h.norm();
    need(r<ONE,"reciprocal series");
    return a*(one-h+A(0,0,0,1+wide(r)*r/(ONE-r)));
}
static A cube(A x){return x*x*x;}
static A ratio(wide num,wide den){
    need(num>=0&&den>0&&num<(wide(1)<<81),"ratio");
    return {num*ONE/den,0,0,1};
}
static H hinv(H v){
    // 1/(v0+d) = (1/v0)*(1-d/v0 + (d/v0)^2/(1+d/v0)).
    need(v.v>=UNIT/2&&v.lo()>0,"reciprocal");
    H a(wide(UNIT)*UNIT/v.v,0,0,1);
    H h=a*H(0,v.a,v.b,v.e);
    i64 r=h.norm();
    need(r<UNIT,"reciprocal series");
    return a*(unit-h+H(0,0,0,1+wide(r)*r/(UNIT-r)));
}

static H fraction(wide num,wide den){
    need(num>=0&&den>0&&num<(wide(1)<<70),"fraction");
    return {num*UNIT/den,0,0,1};
}
// Reduce the precision of normalized coordinates before Horner evaluation.
static A reduced(H x){
    H t=x.down(HIGH-F);
    return {t.v,t.a,t.b,t.e};
}
static H scaled(H x,Patch z){
    // C++ integer division truncates toward zero. Allow for three
    // such divisions and the rounding of the positive radius.
    return {(wide(x.v)*GRID-wide(UNIT)*z.c)/z.h,wide(x.a)*GRID/z.h,
            wide(x.b)*GRID/z.h,wide(x.e)*GRID/z.h+4};
}
static int locate(H x,const vector<Patch>& z){
    // Test neighbors as well, since patch sizes are nonuniform.
    int i=int(std::lower_bound(z.begin(),z.end(),x.v,[](Patch u,i64 v){
          return u.c*(UNIT/GRID)<v;})-z.begin());
    int best=-1;
    wide score=0;
    for(int j=max(0,i-2);j<min(int(z.size()),i+2);++j){
        wide cost=absw(wide(x.v)-z[j].c*(UNIT/GRID))+x.rad();
        if(cost>wide(UNIT/GRID)*z[j].h)continue;
        if(best<0||score*z[j].h>cost*z[best].h){best=j;score=cost;}
    }
    return best;
}
static A evaluate(const Table& t,const A& x,const A& y){
    A out;
    for(int i=t.last-1;i>=0;--i){
        A u;
        for(int j=t.used[i]-1;j>=0;--j){
            u=u*y+A(t.coef[i*n+j]);
        }
        out=out*x+u;
    }
    return out+A(0,0,0,t.err);
}

struct Edge { i64 x,g; };
struct Interval {
    Edge lo,hi;
    Edge mid() const {
        i64 m=(lo.x+hi.x)/2;
        i64 b=checked((wide(hi.x-m)*lo.g+wide(m-lo.x)*hi.g)/(hi.x-lo.x));
        return {m,b};
    }
    i64 len()const{return hi.x-lo.x;}
    i64 sum()const{return lo.x+hi.x;}
};
vector<Edge> edges;
i64 cs,M;
bool zero_diagonal=false;
H beta,invbeta;
// Lower bound on z*(a/b)^3. If a>=b each multiplication is increasing,
// and an upper cap can be applied at every intermediate step.
static i64 portion(i64 z,i64 a,i64 b){
    wide s=z;
    for(int j=0;j<3;++j)s=min(wide(2)*M,s*a/b);
    return checked(s);
}
static A line(i64 left,i64 right,bool first){
    i64 d=(right-left)/2;
    return {(left+right)/2,first?d:0,first?0:d,2};
}
struct Count {
    i64 blocks=0,leaves=0,subdiv=0,calls=0,discard=0;
    int depth=0;
    void add(Count b){
        blocks+=b.blocks;leaves+=b.leaves;subdiv+=b.subdiv;
        calls+=b.calls;discard+=b.discard;depth=max(depth,b.depth);
    }
};
static bool good(Interval x, Interval y,Count& stat,A* gap=nullptr,int* scale=nullptr){
    // x=x0*(1+u), y=y0*(1+v) with u,v affine on the reference box.
    i64 a=x.sum(),b=y.sum();
    if(wide(x.len())*16>a||wide(y.len())*16>b)return false;
    A u(0,wide(x.len())*ONE/a,0,1),v(0,0,wide(y.len())*ONE/b,1);
    A xx=ratio(a,wide(2)*cs),yy=ratio(b,wide(2)*cs);
    // M=ONE forces M0=1 and all positive Gram features to vanish.
    if(M==ONE){
        ++stat.calls;
        A l1=line(portion(x.lo.g,a,b),portion(x.hi.g,a,b),true);
        A l2=line(portion(y.lo.g,b,a),portion(y.hi.g,b,a),false);
        A z=cube((one+u)*reciprocal(one+v));
        A iz=cube((one+v)*reciprocal(one+u));
        A h=(l1*z+l2*iz).down(1)-one+xx*(one+u)+yy*(one+v);
        if(gap)*gap=h;
        if(scale)*scale=0;
        return h.lo()>=0;
    }
    H du(0,wide(x.len())*UNIT/a,0,1),dv(0,0,wide(y.len())*UNIT/b,1);
    H p0=fraction(a,wide(a)+b),q0=unit-p0;
    H lambda=hinv(unit+p0*du+q0*dv);
    H r=q0-p0+(p0*q0).twice()*(dv-du)*lambda;
    H ta=(r*r).twice()-unit;
    int i=locate(ta,px);
    if(i<0)return false;
    A sa=reduced(scaled(ta,px[i]));
    if(sa.norm()>ONE)return false;
    // w0=beta*x0*y0/(x0+y0). For a large x0 use 1/w0 directly.
    bool large=a>wide(2)*cs;
    H w;
    if(large){
        if(b<=cs)return false;
        w=invbeta*(fraction(wide(2)*cs,a)+fraction(wide(2)*cs,b));
    }else{
        w=(fraction(a,wide(2)*cs)*q0)*beta;
        if(w.v>UNIT){large=true;w=hinv(w);}
    }
    H eta=(q0*du+p0*dv+du*dv)*lambda;
    H inv=hinv(unit+w*w);
    H Y0=large?inv:(w*w)*inv;
    H S0=w.twice()*inv;
    H nu=eta.twice()+eta*eta;
    H mu=hinv(unit+Y0*nu);
    H tb=unit-Y0.twice()-Y0.twice()*(unit-Y0)*nu*mu;
    int j=locate(tb,py);
    if(j<0)return false;
    A sb=reduced(scaled(tb,py[j]));
    if(sb.norm()>ONE)return false;
    A sn=reduced(S0*(unit+((unit-Y0.twice())*eta-Y0*eta*eta)*mu));
    const Table& t=tiles[i*ny+j];
    ++stat.calls;
    A G=evaluate(t,sa,sb)*sn;
    // Lower affine functions at the two ends, each possibly capped.
    A l1=line(portion(x.lo.g,a,b),portion(x.hi.g,a,b),true);
    A l2=line(portion(y.lo.g,b,a),portion(y.hi.g,b,a),false);
    A z=cube((one+u)*reciprocal(one+v));
    A iz=cube((one+v)*reciprocal(one+u));
    A lhs=(l1*z+l2*iz).down(1);
    A h=lhs-one+xx*(one+u)+yy*(one+v);
    A result=h.down(t.shift)-G;
    if(gap)*gap=result;
    if(scale)*scale=t.shift;
    return result.lo()>=0;
}
static bool cell(Interval x,Interval y,int depth,Count& stat,int ii,int jj){
    stat.depth=max(stat.depth,depth);
    if(good(x,y,stat))return true;
    if(depth>=60||(x.len()<=1&&y.len()<=1)){
        #pragma omp critical
        std::cerr<<"Unresolved cell "<<ii<<" "<<jj<<" ticks "<<x.lo.x<<" "<<x.hi.x<<" "
                <<y.lo.x<<" "<<y.hi.x<<" at depth "<<depth<<"\n";
        return false;
    }
    ++stat.subdiv;
    if(x.len()>1&&(y.len()<=1||wide(x.len())*y.sum()>=wide(y.len())*x.sum())){
        Edge m=x.mid();
        return cell({x.lo,m},y,depth+1,stat,ii,jj)&&cell({m,x.hi},y,depth+1,stat,ii,jj);
    }
    Edge m=y.mid();
    return cell(x,{y.lo,m},depth+1,stat,ii,jj)&&cell(x,{m,y.hi},depth+1,stat,ii,jj);
}
static bool block(int i,int j,int k,Count& stat){
    ++stat.blocks;
    Interval x{edges[i],edges[i+1]},y{edges[j],edges[k]};
    // For G=0 and g(t)>=1-2t, the diagonal control suffices on
    // [0,3/8]^2 by monotonicity of t^3(1-2t).
    if(zero_diagonal&&8*wide(y.hi.x)<=3*wide(cs))return true;
    wide lower=(wide(x.lo.x)+y.lo.x)*ONE/cs;
    if(lower>=M){++stat.discard;return true;}
    if(k-j>1){
        i64 g=y.lo.g;
        for(int q=j+1;q<=k;++q)g=min(g,edges[q].g);
        y.lo.g=y.hi.g=g;
    }
    i64 gx=portion(min(x.lo.g,x.hi.g),x.lo.x,y.hi.x);
    i64 gy=portion(min(y.lo.g,y.hi.g),y.lo.x,x.hi.x);
    if((gx+gy)/2+lower>=M){++stat.discard;return true;}
    if(k-j==1){
        ++stat.leaves;
        return cell(x,y,0,stat,i,j);
    }
    if(good(x,y,stat))return true;
    int m=(j+k)/2;
    return block(i,j,m,stat)&&block(i,m,k,stat);
}
static int read_data(){
    need((-5>>1)==-3,"arithmetic shift");
    int bits,q,f;
    std::cin>>bits>>q>>f>>n>>l>>p>>nx>>ny;
    need(std::cin&&bits>=86&&bits<=90&&Q==q&&f>=38&&f<=46&&n>=10&&n<=96&&l>0&&p>0&&
         l<=2050&&p<=4098&&nx>0&&ny>0&&nx<4096&&ny<4096,"header");
    B=bits;F=f; ONE=i64(1)<<F; one=A(ONE);
    pre_error=getnum();
    need(pre_error>=0,"bad error");
    read_axis(px,nx);read_axis(py,ny);
    coeff.resize(l*p);
    for(auto& t:coeff)t=getnum();
    int count; i64 bn,bd;
    std::cin>>count>>bn>>bd>>cs>>M;
    need(std::cin&&count>=2&&count<1000000&&bn>0&&bd>0&&cs>0&&
         M>=ONE&&M<(i64(1)<<58),"grid header");
    need(bd==1&&(bn==4||bn==6),"supported beta");
    beta=fraction(bn,bd);invbeta=fraction(bd,bn);
    edges.resize(count);
    i64 last=0;
    zero_diagonal=(M==ONE);
    for(auto& e:edges){
        std::cin>>e.x>>e.g;
        need(std::cin&&last<e.x&&e.x<(i64(1)<<62)&&e.g>=0&&e.g<(i64(1)<<61),"edges");
        last=e.x;
        if(wide(e.g)*cs<wide(ONE)*(cs-2*e.x))zero_diagonal=false;
    }
    need(getnum()==147258369,"missing end marker");
    build();
    return count;
}
int main(){
    int count=read_data();
    int start,stop,chunk;
    std::cin>>start>>stop>>chunk;
    need(std::cin&&0<=start&&start<stop&&stop<count&&chunk>0,"row range");
    int s=0;long long len=0;
    for(auto& t:tiles){s=max(s,t.shift);for(auto k:t.used)len+=k;}
    std::cerr<<"Tables ready, maximum precision reduction "<<s<<", terms "<<len<<"\n";
    std::atomic<bool> bad{false};
    Count stat;
    #pragma omp parallel
    {
        Count local;
        #pragma omp for schedule(dynamic,chunk)
        for(int i=start;i<stop;++i){
            if(!bad&&!block(i,i,count-1,local))bad=true;
        }
        #pragma omp critical
        stat.add(local);
    }
    if(bad)fail("unproved");
    std::cout<<"{\"status\":\"PASS_RANGE\",\"start\":"<<start<<",\"stop\":"<<stop
      <<",\"blocks\":"<<stat.blocks
      <<",\"leaves\":"<<stat.leaves<<",\"subdivisions\":"<<stat.subdiv
      <<",\"max_depth\":"<<stat.depth<<",\"polynomial_enclosures\":"<<stat.calls
      <<",\"M0_prunings\":"<<stat.discard<<",\"max_shift\":"<<s<<"}\n";
    return 0;
}
