import math
from functools import lru_cache
from fractions import Fraction as Q

@lru_cache(maxsize=None)
def power_sums(d):
    # r^d+(1-r)^d, as a polynomial in t=4r(1-r).
    a, b = [Q(2)], [Q(1)]
    if d == 0: return a
    for _ in range(2, d+1):
        c = b + [Q(0)] * max(0, len(a)+1-len(b))
        for k, x in enumerate(a): c[k+1] -= x/4
        a, b = b, c
    return b

def derive(factors, specs, empty_beta=4):
    if not specs:
        assert not factors
        return Q(empty_beta), [], Q(1)
    beta = Q(str(specs[0][0]))
    assert beta > 0 and all(Q(str(b)) == beta and type(m) is int and m >= 1 for b,m in specs)
    orders = [m for b,m in specs]
    assert len(set(orders)) == len(orders)
    q = len(orders)
    matrix = [[Q(0) for _ in range(q)] for _ in range(q)]
    for row in factors:
        w = Q(row['weight']); v = list(map(Q, row['vector']))
        assert w >= 0 and len(v) == q
        for i in range(q):
            for j in range(q): matrix[i][j] += w*v[i]*v[j]
    coeff = {}
    tail = Q(0)
    for i,m in enumerate(orders):
        for j,n in enumerate(orders):
            p = m+n+2
            tail += matrix[i][j]*Q(math.factorial(p-1), 2**p)
            if j < i: continue
            lo,hi = min(m,n),max(m,n)
            pol = [Q(1)] if i == j else power_sums(hi-lo)
            base = matrix[i][j]*Q(math.factorial(p-1),4**(lo+1))
            for k,c in enumerate(pol):
                key = (p,lo+1+k)
                coeff[key] = coeff.get(key,Q(0)) + base*c
    assert tail >= 0
    return beta, [(p,k,c) for (p,k),c in sorted(coeff.items()) if c], 1+tail

def derivative_moments(factors,specs):
    """Exact weighted squared norms of three scale derivatives of features."""
    totals=[[Q(0)]*3 for _ in range(2)]
    for row in factors:
        polys=[{},{},{}]
        for (_,m),c in zip(specs,map(Q,row['vector'])):
            for j,terms in enumerate([[(m,c)],[(m,(m+1)*c),(m+1,-c)],
                [(m,(m+1)*(m+2)*c),(m+1,-(2*m+4)*c),(m+2,c)]]):
                for k,x in terms:polys[j][k]=polys[j].get(k,Q(0))+x
        for measure in range(2):
            for j,pol in enumerate(polys):
                val=sum((a*b*Q(math.factorial(i+k+measure+1),2**(i+k+measure+2))
                    for i,a in pol.items() for k,b in pol.items()),Q(0))
                assert val>=0
                totals[measure][j]+=Q(row['weight'])*val
    return totals
