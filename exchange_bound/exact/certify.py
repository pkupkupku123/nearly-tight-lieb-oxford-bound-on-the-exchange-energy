"""Enclose the continuous gap by affine bounds on adaptive rectangles."""
import hashlib
import json
import os
import subprocess
import tempfile
from fractions import Fraction as Q
from math import factorial, isqrt
from pathlib import Path
from .exact_input import read_witness, cheb, require

BITS=90
COORD=22
TE=Q(1,1<<68)
UE=Q(1,1<<58)

def ceil(q):
    return -((-q.numerator)//q.denominator)

def ellipses(m,kind,terms):
    """Admissible pairs (Bernstein ellipse, R). Only rational comparisons."""
    # On the ellipse z=(w+w^-1)/2, |w|=rho,
    # |T_j|<=rho^m and |U_j|<=(m+1) rho^m for 0<=j<=m.
    eps=TE if kind=='T' else UE
    for a in [7,8,10,12,14,16]:
        # A rational trial radius, rounded to a 16-bit grid for cheap comparisons.
        y=Q(terms*a,8*m)
        e=sum(y**j/factorial(j) for j in range(12))
        rho=Q(ceil(e*65536),65536)
        bound=rho**m*(1 if kind=='T' else m+1)
        def good(k):
            R=Q(k,32)
            return R>1 and bound<=eps*(R-1)*R**(terms-1)
        lo,hi=32,64
        while not good(hi):hi*=2
        while hi>lo+1:
            k=(lo+hi)//2
            if good(k):hi=k
            else:lo=k
        R=Q(hi,32)
        require(good(hi),'Cauchy tail')
        yield (rho+1/rho)/2,(rho-1/rho)/2,R

def patches(m,kind,n):
    """Cover [-1,1] by overlapping patches z = center + H*s, |s|<=1.
    On |s|=R, stay in one ellipse. The omitted terms have absolute
    sum at most TE or UE by the Cauchy coefficient estimate.
    """
    den=1<<COORD
    curves=[]
    # Also limit the width for very low degree. A majorant for the first
    # 72 degrees is valid for every smaller degree and reduces cancellation.
    for a,b,r in ellipses(max(m,72),kind,n):
        # Distance from real c to the ellipse boundary is
        # sqrt((min_{-1<=t<=1}|t-a*c|)^2 + b^2*(1-c^2)).
        curves.append((a.numerator,a.denominator,(b/r)**2,r))
    # A second ellipse, for the propagation of coefficient rounding in
    # the truncated series ring.  Every unit disk has to fit in this one.
    # Unlike the tail ellipse, its majorant is uniformly small.
    order=max(m,72)
    rho=1+Q(11,2*order)
    require(rho**order<=256,'unit disk majorant')
    a,b=(rho+1/rho)/2,(rho-1/rho)/2
    cp,cq=a.numerator,a.denominator
    b2=b*b
    def valid(c,h):
        if cp*c<=den*cq:
            if (den*den-c*c)*b2.numerator<h*h*b2.denominator:return False
        elif den*cp-c*cq<cq*h:return False
        for p,q,z,R in curves:
            if p*c<=den*q:
                if (den*den-c*c)*z.numerator>=h*h*z.denominator:return True
            elif (den*p-c*q)*R.denominator>=q*h*R.numerator:return True
        return False
    def radius(h):
        return h+(h+2)//3
    v=0
    out=[]
    while v<den:
        lo,hi=0,(den-v+1)//2+1
        while lo+1<hi:
            w=(lo+hi)//2
            if valid(v+w,radius(w)):lo=w
            else:hi=w
        require(lo>=1 and v+lo<=den and valid(v+lo,radius(lo)),'patch too thin')
        out.append((v+lo,radius(lo)))
        v+=2*lo
    return [(-c,h) for c,h in reversed(out)]+out

def clenshaw_error(C,B,n,bits=BITS):
    """An upper bound for all errors before local compression and evaluation."""
    # n T and n U coefficients per patch. Both stages use one downward
    # rounding per recurrence coefficient, with scale 2^BITS.
    l,p=len(C),len(C[0])
    norm=Q(int(sum(sum(map(abs,row)) for row in C)),int(B))
    qt=Q(1,1<<bits)
    err0=qt*l*p*p
    err1=(norm+qt*l*p)*(TE*(p+UE)+UE)
    # Error insertions e(s) multiply a basis polynomial IN THE QUOTIENT
    # R[s]/(s^n). The sup norm of the full polynomial on the real segment
    # would not control partial sums. On the unit circle, Parseval and
    # Cauchy-Schwarz give an l1 bound for the retained coefficients of
    # 256*sqrt(n) (times k+1 for U_k), valid for every shorter prefix too.
    L=256*(1+isqrt(n-1))
    err2=qt*(1+TE)*L*l*n*(p*(p+1)//2)
    err3=qt*L*l*n*n
    return err0+err1+err2+err3

def fraction_bits(mass):
    # Enough headroom for the two scaled cubic terms and their sum.
    for bits in range(46,37,-1):
        if ceil(mass*(1<<bits))<1<<58:return bits
    raise ValueError('mass constant exceeds the fixed-point range')

def tile_input(C,B,n):
    bits=90 if len(C)<=802 else (88 if len(C)<=1602 else 86)
    qx=patches(len(C)-1,'T',n)
    qy=patches(len(C[0])-1,'U',n)
    err=ceil((1<<bits)*clenshaw_error(C,B,n,bits))
    def emit():
        for row in qx+qy:yield row
        for row in C:yield [(v<<bits)//B for v in row]
    table=''.join(' '.join(map(str,row))+'\n' for row in emit()).encode()
    return bits,n,len(C),len(C[0]),len(qx),len(qy),err,table

def assemble(d,info,tiles):
    bits,n,l,p,nx,ny,err,table=tiles
    FRAC=fraction_bits(Q(d['M0']))
    info.update(terms=n,fraction_bits=FRAC,table_bits=bits,x_patches=nx,y_patches=ny,table_error=str(Q(err,1<<bits)))
    head=' '.join(map(str,[bits,COORD,FRAC,n,l,p,nx,ny,err]))+'\n'
    def emit():
        b=Q(d['beta'])
        yield [len(d['x']),b.numerator,b.denominator,d['x_scale'],ceil(Q(d['M0'])*(1<<FRAC))]
        # Lower g values at vertices yield a lower affine interpolant.
        for x,g in zip(d['x'],d['g']):yield [x,(g<<FRAC)//d['g_scale']]
        yield [147258369]
    text=''.join(' '.join(map(str,row))+'\n' for row in emit())
    return info,head.encode()+table+text.encode()

def prepare(path, n=42, workers=1):
    d, M, den, info = read_witness(path, workers)
    C, B = cheb(M, den, workers)
    del M
    return assemble(d, info, tile_input(C, B, n))


def verify(path, output, workers=1, chunk=16, start=0, stop=None):
    """Verify the upper triangle, or a specified half-open range of rows."""
    require(workers >= 1 and chunk >= 1, 'positive worker and chunk counts required')
    info, data = prepare(path, workers=workers)
    count = info['intervals']
    stop = count if stop is None else stop
    require(0 <= start < stop <= count, 'invalid interval range')
    print('Input checked, continuous test pending', info, flush=True)
    root = Path(__file__).resolve().parent
    code = hashlib.sha256()
    for name in ['certify.py', 'exact_input.py', 'pi.py', 'boxes.cpp']:
        code.update(name.encode())
        code.update((root/name).read_bytes().replace(b'\r\n', b'\n'))
    with tempfile.TemporaryDirectory(prefix='exchange-proof-') as wd:
        binary = Path(wd)/'verify'
        flags = ['-O3', '-std=c++17', '-fopenmp', '-Wall', '-Wextra',
                 '-fsanitize=undefined', '-fno-sanitize-recover=undefined']
        subprocess.run(['g++', *flags, str(root/'boxes.cpp'), '-o', str(binary)], check=True)
        env = dict(os.environ, OMP_NUM_THREADS=str(workers))
        bounds = f'{start} {stop} {chunk}\n'.encode()
        proc = subprocess.run([str(binary)], input=data+bounds,
                              stdout=subprocess.PIPE, env=env, check=True)
        result = json.loads(proc.stdout)
    require(result['status'] == 'PASS_RANGE' and
            (result['start'], result['stop']) == (start, stop), 'incomplete verification')
    info.update(result)
    full = start == 0 and stop == count
    info.update(status='PASS_CONTINUOUS_EXACT_VERIFICATION' if full else 'PASS_PARTIAL_DOMAIN',
                code_sha256=code.hexdigest())
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(info), flush=True)
    return info
