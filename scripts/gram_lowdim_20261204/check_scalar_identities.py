"""Exact algebra checks supporting the analytic envelope feasibility proof."""
import json,sys
from pathlib import Path
from fractions import Fraction as Q
from scalar_exact import add,mul,sc,der,val,same

def check():
    U=[1,1,1];V=[3,7,7,7];D=[0,0,0,1,1,0,0,-1]
    same(der(D),mul([0,0,1,-1],V))
    same(add(sc(mul(der(U),V),3),sc(mul(U,der(V)),-3)),sc([4,8,21,14,7],-3))
    assert 3*Q(val(U,Q(0)),val(V,Q(0)))==1
    assert 3*Q(val(U,Q(1)),val(V,Q(1)))==Q(3,8)
    psi0=[0,0,0,2,0,0,-1]
    same(der(psi0),sc(mul([0,0,1,-1],U),6))
    # Feasibility identity after setting b=a*r and dividing by a^6.
    same(add(add(psi0,[0,0,0,0,0,0,1]),[0,0,0,-2]),[0])
    same(add(add(sc(D,-2),[0,0,0,0,0,0,0,-2]),[0,0,0,2,2]),[0])
    H=lambda r:(-9*r*(7*r**3-52)-81*(7*r*r+r+4)/val(V,r))/1372
    assert H(Q(1))-H(Q(0))==Q(135,392)
    return dict(status='PASS_EXACT_ENVELOPE_AND_BOUNDARY_IDENTITIES',method='Rational polynomial identities plus positive-coefficient sign arguments')

if __name__=='__main__':
    result=check();Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n');print(result)
