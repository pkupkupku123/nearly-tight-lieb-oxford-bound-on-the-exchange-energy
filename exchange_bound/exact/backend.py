from . import control as affine, arithmetic, gram as certificate, kernel, pi as scalar

def enable():
    import gmpy2
    arithmetic.S = gmpy2.mpz(10)**220
    for module in (affine, kernel):
        module.S = arithmetic.S
    for module in (affine, kernel, certificate, scalar):
        module.Q = gmpy2.mpq
    kernel.prepared_point_terms.cache_clear()
    affine.prepared.cache_clear()
