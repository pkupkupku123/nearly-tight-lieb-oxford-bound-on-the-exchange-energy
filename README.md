# Nearly Tight Lieb–Oxford Bound on the Exchange Energy

Reproducible numerical optimization, exact verification, and final results for the article by Ye Li. [https://arxiv.org/abs/2612.19596] The result files correspond to Table I of the main text and the continuous verification described in the Supplemental Material.

The final witness at $D=512$ and $\beta=6$ establishes

$$
C_* \leq 1.091839180624 < 1.091840 < C_1+\delta,\qquad \delta=2.3\times 10^{-5}.
$$

## Contents

- `exchange_bound/`: PSD Gram optimization, control construction, and continuous exact verification.
- `reproduce.py`: command-line entry point.
- `results/Table_I.csv`: the bounds in Table I, rounded upward to six decimal places.
- `results/Table_I/D_*_beta_*.json.gz`: complete rational witnesses, one file per distinct result. For each $\beta$, the $D=1$ row uses the zero Gram witness for $D=0$.

Each compressed result is a single complete JSON document. Python reads it directly without extracting or joining files.

## Installation

Use Python 3.12 and install the dependencies. The default continuous verifier and the adaptive control builder also require `g++` with C++17, OpenMP, signed 128-bit integers and the undefined behavior sanitizer. On Windows, run the following commands in Ubuntu under WSL.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the following commands from the repository root. Keep Python assertions enabled when running the code.

## Reproduce Table I

```sh
python reproduce.py check
```

This command reconstructs the Gram matrix from the rational factors, checks that the weights are nonnegative, verifies the grid and exterior conditions, and recomputes the integral and the upward rounding in both columns of Table I. Verifying the continuous inequality between grid nodes requires the separate `verify` command below.

| $D$ | $\beta$ | Exact-witness upper bound | Table I |
| ---: | ---: | ---: | ---: |
| 0 | 4 | 1.248988456556 | 1.248989 |
| 0 | 6 | 1.248988456556 | 1.248989 |
| 1 | 4 | 1.248988456556 | 1.248989 |
| 1 | 6 | 1.248988456556 | 1.248989 |
| 2 | 4 | 1.186409171802 | 1.186410 |
| 2 | 6 | 1.213190252481 | 1.213191 |
| 4 | 4 | 1.158513533518 | 1.158514 |
| 4 | 6 | 1.152855763001 | 1.152856 |
| 8 | 4 | 1.121729501340 | 1.121730 |
| 8 | 6 | 1.122353613896 | 1.122354 |
| 16 | 4 | 1.101708135166 | 1.101709 |
| 16 | 6 | 1.102082122074 | 1.102083 |
| 32 | 4 | 1.094660077240 | 1.094661 |
| 32 | 6 | 1.094393877571 | 1.094394 |
| 64 | 4 | 1.092569220364 | 1.092570 |
| 64 | 6 | 1.092394951587 | 1.092395 |
| 128 | 4 | 1.092020246514 | 1.092021 |
| 128 | 6 | 1.091959334042 | 1.091960 |
| 256 | 4 | 1.091884541687 | 1.091885 |
| 256 | 6 | 1.091861469863 | 1.091862 |
| 512 | 4 | 1.091849710996 | 1.091850 |
| 512 | 6 | 1.091839180624 | 1.091840 |

## Continuous exact verification

For the main result, run

```sh
python reproduce.py verify results/Table_I/D_512_beta_6.json.gz --workers 8 --output work/D_512_beta_6_verification.json
```

Repeat with each distinct result file to verify all of Table I. The verifier computes the Chebyshev coefficients of $G$ exactly. On each rectangle it approximates the gap $F$ by a plane and bounds the error, including Taylor remainders and rounding errors. If the minimum of the plane is smaller than the error bound, it subdivides the rectangle and repeats the test. Only rational and integer arithmetic enters the proof.

A complete run ends with `PASS_CONTINUOUS_EXACT_VERIFICATION`. The verifier compiles the C++ helper in a temporary directory. Verification is computationally intensive at large $D$. Choose `--workers` to suit the available CPU and memory.

For a short execution check on a nontrivial region, run

```sh
python reproduce.py verify results/Table_I/D_2_beta_6.json.gz --start 404 --stop 406 --output work/D_2_beta_6_region.json
```

The range is half-open in grid-interval indices. A subset ends with `PASS_PARTIAL_DOMAIN` and does not establish the full bound. For small dimensions, `--hessian` selects the original Python verifier with resumable range checks.

## Numerical optimization and control construction

Optimize the Gram matrix and the piecewise affine control jointly at fixed $\beta$ (`4` by default, or `6`).

```sh
python reproduce.py optimize --D 2 --beta 4 --grid 360 --rounds 40 --workers 4 --output work/D_2_candidate.json
```

The optimization uses a normalized Laguerre basis for stable kernel evaluation, complete-grid constraint separation, nonnegative Gram directions, dual eigenvector pricing, and spectral recompression. It exports the coefficients in the monomial basis used in the paper. A numerical candidate alone is not a rigorous bound.

An existing final witness at the same scale can supply starting directions.

```sh
python reproduce.py optimize --D 8 --beta 6 --grid 360 --rounds 40 --workers 4 --warm-start results/Table_I/D_8_beta_6.json.gz --output work/D_8_candidate.json
```

The disk-backed basis for column generation contains $N(N+1)D(D+1)/4$ floating-point entries for $N$ grid nodes. Grid size, starting directions and solver behavior affect the numerical candidate. A new search need not reproduce the identical factors stored in Table I.

Construct a rational control on a finer grid, then verify it.

```sh
python reproduce.py build work/D_2_candidate.json --grid 1200 --workers 4 --output work/D_2_witness.json.gz
python reproduce.py verify work/D_2_witness.json.gz --workers 4 --output work/D_2_verification.json
```

`build` also accepts a final witness as its source and preserves its Gram factors. It solves the fixed-kernel control problem, adds positive margins, rounds the control upward, and computes a rational upper bound. If verification encounters an unresolved rectangle, refine the grid or increase the padding and verify again.

For large $D$, `--rank` restricts the Gram matrix to a subspace of smooth Laguerre profiles. The semidefinite solver adds grid constraints as needed. With this option, `--rounds` sets the maximum number of solver iterations. The `--adaptive` builder refines the mesh where the control has high curvature and increases the nodal values where needed. To try this workflow on a small example, run

```sh
python reproduce.py optimize --D 8 --beta 6 --rank 6 --grid 100 --rounds 90 --workers 2 --output work/projected.json
python reproduce.py build work/projected.json --adaptive --grid 1500 --workers 2 --output work/projected.json.gz
python reproduce.py verify work/projected.json.gz --workers 2 --output work/projected_verification.json
```

## Result format and paper notation

The fields of each result file are:

| Field | Meaning |
| --- | --- |
| `D`, `beta` | Basis dimension $D$ and scale $\beta$. |
| `w`, `v` | Rational weights $w_\ell\geq0$ and coefficients $v_{\ell m}$, in order $m=1,\ldots,D$. |
| `x`, `x_scale` | Integer grid coordinates. The nodes are `x[i]/x_scale`. |
| `g`, `g_scale` | Integer control values. $g(x_i)=\texttt{g[i]/g_scale}$. |
| `M0` | Exact uniform bound $1+\sum_\ell w_\ell\int_0^\infty q\phi_\ell(q)^2\,dq$. |
| `J_over_2pi` | Exact value of $J[f]/(2\pi)$. |
| `C_upper` | Rational upper bound on $C_*$. |

Rational strings represent exact fractions or terminating decimals. The factors define

$$
\phi_\ell(q)=e^{-q/\beta}\sum_{m=1}^D\frac{v_{\ell m}q^m}{\beta^{m+1}},
\qquad M_{mn}=\sum_\ell w_\ell v_{\ell m}v_{\ell n}.
$$

On the stored interval $[x_0,L]$, interpolate **$g=2f/x^6$** affinely between nodes, so $f(x)=x^6g(x)/2$. Use $f(x)=M_0x^6/2$ for $0\leq x<x_0$ and $f(x)=0$ for $x>L$. The verification checks $L\geq M_0$ and the origin cross-region condition exactly.

With $A=J[f]/(2\pi)$,

$$
A=\frac{M_0x_0^2}{2}+\int_{x_0}^L xg(x)\,dx,
\qquad C_*^3\leq\frac{27\pi}{2}A\leq C_{\rm upper}^3.
$$

The last inequality is checked with an upper rational enclosure of $\pi$. The first inequality also requires a successful full continuous verification. At $D=512$ and $\beta=6$, the stored witness has 30,860 grid nodes, $x_0=3.930384\times10^{-8}$, and $L=32768$, as described in the Supplemental Material.
