"""Exact derivative moments by a common-denominator Gram contraction."""
import math
import gmpy2 as g

def raw_matrix(factors,specs):
    q=len(specs);rows=[];den=g.mpz(1)
    for f in factors:
        w=g.mpq(f['weight']);v=[g.mpq(x) for x in f['vector']]
        assert w>=0 and len(v)==q
        common=g.mpz(1)
        for x in v:common=g.lcm(common,x.denominator)
        integers=[x.numerator*(common//x.denominator) for x in v]
        rowden=w.denominator*common**2
        den=g.lcm(den,rowden);rows.append((w.numerator,rowden,integers))
    numer=[[g.mpz(0) for _ in range(q)] for _ in range(q)]
    for w,d,v in rows:
        scale=w*(den//d)
        for i in range(q):
            vi=scale*v[i]
            for j in range(i,q):numer[i][j]+=vi*v[j]
    return [[g.mpq(numer[min(i,j)][max(i,j)],den) for j in range(q)] for i in range(q)]

def moments(factors,specs):
    if not specs:return [[g.mpq(0)]*4 for _ in range(2)]
    orders=[m for _,m in specs];matrix=raw_matrix(factors,specs)
    n=max(orders)+1;B=[[g.mpq(0) for _ in range(n)] for _ in range(n)]
    for i,m in enumerate(orders):
        for k,r in enumerate(orders):B[m][r]=matrix[i][k]
    totals=[[g.mpq(0)]*4 for _ in range(2)]
    for j in range(4):
        n=len(B)
        for measure in range(2):
            value=g.mpq(0)
            for m in range(n):
                for r in range(m,n):
                    value+=(1 if m==r else 2)*B[m][r]*g.mpq(math.factorial(m+r+measure+1),2**(m+r+measure+2))
            assert value>=0;totals[measure][j]=value
        if j==3:break
        # T_j sends p(q) to (j+1)p(q)+q*p'(q)-q*p(q).
        C=[[g.mpq(0) for _ in range(n+1)] for _ in range(n+1)]
        for m in range(n):
            for r in range(n):
                v=B[m][r];cm=j+1+m;cr=j+1+r
                C[m][r]+=cm*cr*v;C[m+1][r]-=cr*v
                C[m][r+1]-=cm*v;C[m+1][r+1]+=v
        B=C
    return totals
