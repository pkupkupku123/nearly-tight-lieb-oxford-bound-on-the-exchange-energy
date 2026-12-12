"""Exact GMP implementation of the frozen 220-place integer/rational arithmetic.

Only scalar number representations change; the affine and kernel verification
formulas remain in their frozen source files. No floating acceptance is added.
"""
import hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'scripts/gram_lowdim_20261204'))
import affine_verify as affine
import gram_exact_arithmetic as arithmetic
import gram_certificate as certificate
import verify_gram_high_precision as kernel
import scalar_exact as scalar

def enable():
    import gmpy2
    arithmetic.S=gmpy2.mpz(10)**220
    for module in (affine,kernel):module.S=arithmetic.S
    for module in (affine,kernel,certificate,scalar):module.Q=gmpy2.mpq
    kernel.prepared_point_terms.cache_clear();affine.prepared.cache_clear()
    return dict(backend='gmpy2_exact_mpz_mpq',gmpy2_version=gmpy2.version(),decimal_places=220,
                backend_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                dependency_sha256={Path(m.__file__).resolve().relative_to(ROOT).as_posix():hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                                   for m in (affine,kernel,certificate,arithmetic,scalar)})
