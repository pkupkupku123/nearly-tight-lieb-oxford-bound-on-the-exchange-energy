from fractions import Fraction as Q

def ceiling(q):return -((-q.numerator)//q.denominator)

def atan_bounds(q,n=32):
    s=sum((Q((-1)**k,(2*k+1)*q**(2*k+1)) for k in range(n)),Q(0))
    t=s+Q((-1)**n,(2*n+1)*q**(2*n+1))
    return min(s,t),max(s,t)

def pi_bounds():
    a,b=atan_bounds(5);c,d=atan_bounds(239)
    return 16*a-4*d,16*b-4*c

def decimal_cube_bounds(lo,hi,places=13):
    scale=10**places
    def floor_root(q):
        low,high=0,2*scale
        while high-low>1:
            mid=(high+low)//2
            if Q(mid,scale)**3<=q:low=mid
            else:high=mid
        return low
    return Q(floor_root(lo),scale),Q(floor_root(hi)+1,scale)
