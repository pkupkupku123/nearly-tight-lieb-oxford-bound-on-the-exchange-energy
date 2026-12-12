"""Outward-rounded integer intervals at 220 decimal places for large bases."""
S=10**220


def up(n,d):
    assert d>0
    return -((-n)//d)


def imul(x,y):
    vals=(x[0]*y[0],x[0]*y[1],x[1]*y[0],x[1]*y[1])
    return min(vals)//S,up(max(vals),S)


def iadd(x,y):return x[0]+y[0],x[1]+y[1]
def isub(x,y):return x[0]-y[1],x[1]-y[0]


def cmul(x,y):
    return isub(imul(x[0],y[0]),imul(x[1],y[1])),iadd(imul(x[0],y[1]),imul(x[1],y[0]))


def cpow(x,n):
    r=((S,S),(0,0))
    while n:
        if n&1:r=cmul(r,x)
        n>>=1
        if n:x=cmul(x,x)
    return r


def positive_power(v,n,upper):
    assert v>=0 and n>=0
    r=S
    for _ in range(n):r=up(r*v,S) if upper else r*v//S
    return r


def t_bounds(a,b,c,d):
    low=min(4*a*d*S//(a+d)**2,4*b*c*S//(b+c)**2)
    if a<=d and c<=b:high=S
    elif b<c:high=up(4*b*c*S,(b+c)**2)
    else:high=up(4*a*d*S,(a+d)**2)
    return low,high
