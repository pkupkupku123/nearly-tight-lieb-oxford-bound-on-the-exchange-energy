// Numerical refinement aid only. Always run reproduce.py verify on the final file.
#define main unrelated_verification_entry
#include "../exact/boxes.cpp"
#undef main
#include <iomanip>
#include <cmath>
struct Repair {
    vector<double> pad;
    Count stat;
    double atol,rtol;
    Repair(size_t n,double a,double r):pad(n),atol(a),rtol(r){}
    void leaf(Interval x,Interval y,int depth,int ii,int jj){
        A g;
        int scale=-1;
        if(good(x,y,stat,&g,&scale))return;
        if(scale>=0){
            double d=std::ldexp(1.,scale-F),lo=-g.lo()*d;
            double r=double(x.hi.x)/double(y.lo.x);
            double upper=2*lo*r*r*r;
            if(ii==jj)upper=lo; // AM-GM with the same increment at both ends
            double floor=atol+rtol*max(y.lo.g,y.hi.g)/ONE;
            if(upper<=pad[jj])return;
            double unc=g.e*d*upper/lo;
            if(depth>=18||unc<=.12*upper+floor){
                pad[jj]=upper;return;
            }
        }
        if(depth>=45||(x.len()==1&&y.len()==1))fail("no patch");
        ++stat.subdiv;
        if(x.len()>1&&(y.len()<=1||wide(x.len())*y.sum()>=wide(y.len())*x.sum())){
            Edge m=x.mid();
            leaf({x.lo,m},y,depth+1,ii,jj);
            leaf({m,x.hi},y,depth+1,ii,jj);
        }else{
            Edge m=y.mid();
            leaf(x,{y.lo,m},depth+1,ii,jj);
            leaf(x,{m,y.hi},depth+1,ii,jj);
        }
    }
    void walk(int i,int j,int k){
        Interval x{edges[i],edges[i+1]},y{edges[j],edges[k]};
        if(zero_diagonal&&8*wide(y.hi.x)<=3*wide(cs))return;
        wide lower=(wide(x.lo.x)+y.lo.x)*ONE/cs;
        if(lower>=M)return;
        if(k-j>1){
            i64 g=y.lo.g;
            for(int q=j+1;q<=k;++q)g=min(g,edges[q].g);
            y.lo.g=y.hi.g=g;
        }
        i64 gx=portion(min(x.lo.g,x.hi.g),x.lo.x,y.hi.x);
        i64 gy=portion(min(y.lo.g,y.hi.g),y.lo.x,x.hi.x);
        if((gx+gy)/2+lower>=M)return;
        if(k-j==1){leaf(x,y,0,i,j);return;}
        if(good(x,y,stat))return;
        int m=(j+k)/2;
        walk(i,j,m);walk(i,m,k);
    }
};
int main(int argc,char**argv){
    int count=read_data();
    vector<double> pad(count);
    double a=argc>1?std::stod(argv[1]):1.e-9;
    double r=argc>2?std::stod(argv[2]):2.e-8;
    Count stats;
    #pragma omp parallel
    {
        Repair proj(count,a,r);
        #pragma omp for schedule(dynamic)
        for(int i=0;i<count-1;++i)proj.walk(i,i,count-1);
        #pragma omp critical
        {
            for(int i=0;i<count;++i)pad[i]=max(pad[i],proj.pad[i]);
            stats.add(proj.stat);
        }
    }
    std::cerr<<"Heuristic padding, calls "<<stats.calls<<" splits "<<stats.subdiv<<"\n";
    std::cout<<std::setprecision(18);
    for(int i=0;i<count;++i)std::cout<<max(pad[i],i?pad[i-1]:0.)<<"\n";
}
