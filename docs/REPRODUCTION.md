# Reproduction commands

Run from the repository root. The release entry point also works by absolute
path. Python 3.12 on Windows was used for the release checks; the frozen
production computations used Python 3.9.5 on Linux. Install `requirements.txt`
for numerical optimization and the independent exact audits.

## Check the archived result

```sh
python reproduce.py
python reproduce.py audit
python reproduce.py audit --dimension 128
```

The first command uses only the standard library. The audit additionally
rederives the rational Gram kernel and Fourier-feature identities, checks rank,
and recomputes the exact derivative moments used in the high-dimensional
verification. It extracts the compressed receipts into ignored `*.shards/`
directories and writes reports under `results/`. It does not traverse all
continuum rectangles again.

## Repeat continuum verification

```sh
python reproduce.py verify --dimension 128 --workers 8
```

Choose any of `0,1,2,4,8,16,32,64,128`. The certificate fixes all inputs,
including the rational PSD factors, control function, origin/tail extension,
and claimed bound. Every accepted proof rectangle uses exact rational
arithmetic or outward-rounded integer intervals with 220 decimal places.
The floating-point optimizers do not decide acceptance.

Use Linux/WSL for parallel verification. On Windows use `--workers 1`.
Partial results under `results/verify_D128.shards/` are resumable. For an
independent fresh traversal, choose a new report path:

```sh
python reproduce.py verify --dimension 128 --workers 8 --output results/fresh_D128.json
```

The single-band `smoke` command exercises the actual verifier on part of a
published certificate. It is not a complete proof.

`python reproduce.py smoke-optimizer` independently compares the matrix-free
optimizer's products and warm-started LPs with explicit full-grid LPs on a small
problem, using the original scientific regression check.

## Numerical search

```sh
python reproduce.py optimize --dimension 2 --grid 24 --rounds 1 --workers 1
python reproduce.py optimize --dimension 8 --grid 2880 --rounds 100 --workers 8
python reproduce.py optimize --dimension 128 --grid 720 --rounds 200
```

The low-dimensional entry uses the archived final parameters as warm starts.
The D=128 entry reruns the winning `continue_affine` strategy from its archived
D=128 seed (random seed 7102), using the original recompressed optimizer.
The original campaign switched optimizer implementations after an interrupted
round-91 checkpoint; it is not claimed that a new uninterrupted run follows the
same iteration history. The original winning parameters and history are included.

Search grids are coarser than final certification grids. The final D=128
control has **13,003 nodes on [10^-6, 512]**; `grid=11520` is the dense central
segment parameter, not the total node count. The parameters `--grid` and
`--rounds` describe numerical exploration. Small values are useful smoke tests,
not substitutes for the published result. High-dimensional searches rebuild
large basis caches and can require substantial RAM and disk space.

## Reevaluate and reconstruct the final certificate

```sh
python reproduce.py evaluate --dimension 128
python reproduce.py build --dimension 128
```

`evaluate` recomputes the finite-grid control LP for the published rational
kernel on the original 13,003-node grid. The reference numerical objective is
approximately 1.093473660424. This is a large calculation: the grid contains
84,545,506 unordered node pairs. The numerical result can vary with the solver
and platform.

`build` reconstructs the padded rational candidate from the frozen kernel and
archived fine-grid control. Its numerical padding settings are margin 5e-7,
cushion 5e-8, and curvature factor 1/4. The source kernel is hash-pinned. Newly
built candidates are stored under `results/build_D128/affine_v2/` and require
fresh verification:

```sh
python reproduce.py verify --input results/build_D128/affine_v2/certificate.json --output results/rebuilt_D128.json --workers 8
```

The certificate's construction-time `UNVERIFIED` label remains unchanged.
A separate successful verification report establishes the bound for that
certificate hash. `build` also accepts lower dimensions; their builders use
the corresponding frozen source and settings.

## Environment

`requirements.txt` pins the release-tested environment. The common original
production versions were NumPy 1.26.4, SciPy 1.13.1, mpmath 1.3.0, Numba 0.60.0,
and gmpy2 2.2.1. The release also uses HiGHS through highspy 1.12.0 and
threadpoolctl 3.6.0. The archived winning candidate records HiGHS 1.11.0;
`requirements-production.txt` records the original numerical versions.
Numerical LP results may differ between versions; exact
certificate verification is the criterion for a rigorous bound.

Frozen HPC routines request up to 48 numerical threads. The release wrapper
caps the evaluator/builder thread request to Numba's available local threads.
No cluster account or external data download is required.
