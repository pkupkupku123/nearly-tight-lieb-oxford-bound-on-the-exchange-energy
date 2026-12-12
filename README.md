# Nearly Tight Lieb–Oxford Bound on the Exchange Energy

> **Data availability:** `results/Table_I/D_128.json.gz` is awaiting manual upload. The other seven result files are present. The all-results check and the D=128 verification require that complete file.

Reproducible numerical optimization, exact verification, and final results for the article by Ye Li. The result files correspond to Table I of the main text and the continuous verification described in the Supplemental Material.

The final witness establishes

$$
C_* \leq 1.093478866 < 1.0935.
$$

## Contents

- `exchange_bound/`: PSD Gram optimization, control construction, and continuous exact verification.
- `reproduce.py`: command-line entry point.
- `results/Table_I.csv`: the bounds in Table I, rounded upward to five decimal places.
- `results/Table_I/D_*.json.gz`: complete rational witnesses, one file for each distinct result. The zero Gram witness `D_0.json.gz` also supplies the identical bound at $D=1$.

Each compressed result is a single complete JSON document. Python reads it directly; no extraction or joining of files is required.

## Installation

Use Python 3.12 and install the dependencies:

```sh
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux or macOS:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the following commands from the repository root. Assertions are part of the exact verifier: do not use `python -O`.

## Reproduce Table I

```sh
python reproduce.py check
```

This command derives the Gram kernel and its derivative moments from the rational factors, checks positivity of the weights, validates the grid and exterior-domain conditions, recomputes the integral exactly, and checks the upper bound and table rounding. It does not perform the rectangle traversal needed to verify the continuous control inequality.

| $D$ | $\beta$ | Exact-witness upper bound | Table I |
| ---: | ---: | ---: | ---: |
| 0 | 4 | 1.248989049 | 1.24899 |
| 1 | 4 | 1.248989049 | 1.24899 |
| 2 | 4 | 1.186409794 | 1.18641 |
| 4 | 4 | 1.158514894 | 1.15852 |
| 8 | 4 | 1.121731707 | 1.12174 |
| 16 | 4 | 1.102777738 | 1.10278 |
| 32 | 4 | 1.095288503 | 1.09529 |
| 64 | 4 | 1.093782727 | 1.09379 |
| 128 | 4 | 1.093478866 | 1.09348 |

## Continuous exact verification

For the main result, run:

```sh
python reproduce.py verify results/Table_I/D_128.json.gz --workers 8 --output work/D_128_verification.json
```

Repeat with each result file to verify every distinct witness in Table I. The verifier uses exact rational numbers and outward-rounded integer intervals at 220 decimal places. It combines rectangle bounds, separated and combined Hessian bounds, third derivative remainders, and adaptive subdivision. No floating-point comparison accepts a proof step.

A complete run ends with `PASS_CONTINUOUS_EXACT_VERIFICATION`. Verification is computationally intensive, especially for large $D$; choose `--workers` for the available CPU and memory. Completed ranges are saved under `work/`, and the same command resumes them after checking the input and code hashes.

For a short execution check on a nontrivial region:

```sh
python reproduce.py verify results/Table_I/D_128.json.gz --start 404 --stop 406 --output work/D_128_region.json
```

The range is half-open in grid-interval indices. A subset ends with `PASS_PARTIAL_DOMAIN` and does not establish the full bound.

## Numerical optimization and control construction

Optimize the Gram matrix and the piecewise affine control jointly at fixed $\beta=4$:

```sh
python reproduce.py optimize --D 2 --grid 360 --rounds 40 --workers 4 --output work/D_2_candidate.json
```

The optimization uses a normalized Laguerre basis for stable kernel evaluation, complete-grid constraint separation, nonnegative Gram directions, dual eigenvector pricing, and spectral recompression. It exports the coefficients in the monomial basis used in the paper. A numerical candidate alone is not a rigorous bound.

An existing final witness can supply starting directions, for example:

```sh
python reproduce.py optimize --D 128 --grid 720 --rounds 200 --workers 8 --warm-start results/Table_I/D_128.json.gz --output work/D_128_candidate.json
```

The disk-backed optimization basis contains $N(N+1)D(D+1)/4$ floating-point entries for $N$ grid nodes. High-dimensional searches need substantial disk space and memory. Grid size, number of iterations, starting directions, and solver behavior affect the numerical candidate; a new search need not reproduce the identical factors stored in Table I.

Construct a rational control on a finer grid, then verify it:

```sh
python reproduce.py build work/D_2_candidate.json --grid 5760 --workers 4 --output work/D_2_witness.json.gz
python reproduce.py verify work/D_2_witness.json.gz --workers 4 --output work/D_2_verification.json
```

`build` also accepts a final witness as its source and preserves its Gram factors. It solves the fixed-kernel control problem, adds configurable positive margins and curvature padding, rounds the control upward, and computes a rational upper bound. These padding steps produce a candidate for the continuous verifier. If verification encounters an unresolved rectangle, refine the grid or increase the padding and verify again.

## Result format and paper notation

The fields of each result file are:

| Field | Meaning |
| --- | --- |
| `D`, `beta` | Basis dimension $D$ and scale $\beta$. |
| `w`, `v` | Rational weights $w_\ell\geq0$ and coefficients $v_{\ell m}$, in order $m=1,\ldots,D$. |
| `x`, `x_scale` | Integer grid coordinates; the nodes are `x[i]/x_scale`. |
| `g`, `g_scale` | Integer control values; $g(x_i)=\texttt{g[i]/g_scale}$. |
| `M0` | Exact uniform bound $1+\sum_\ell w_\ell\int_0^\infty q\phi_\ell(q)^2\,dq$. |
| `J_over_2pi` | Exact value of $J[f]/(2\pi)$. |
| `C_upper` | Rational upper bound on $C_*$. |

Rational strings represent exact fractions or terminating decimals. The factors define

$$
\phi_\ell(q)=e^{-q/\beta}\sum_{m=1}^D\frac{v_{\ell m}q^m}{\beta^{m+1}},
\qquad M_{mn}=\sum_\ell w_\ell v_{\ell m}v_{\ell n}.
$$

On the stored interval $[\delta,L]$, interpolate **$g=2f/x^6$** affinely between nodes, so $f(x)=x^6g(x)/2$. Use $f(x)=M_0x^6/2$ for $0\leq x<\delta$ and $f(x)=0$ for $x>L$. The verification checks $L\geq M_0$ and the origin cross-region condition exactly.

With $A=J[f]/(2\pi)$,

$$
A=\frac{M_0\delta^2}{2}+\int_\delta^L xg(x)\,dx,
\qquad C_*^3\leq\frac{27\pi}{2}A\leq C_{\rm upper}^3.
$$

The last inequality is checked with an upper rational enclosure of $\pi$. The first inequality also requires a successful full continuous verification. At $D=128$, the stored witness has 13,003 grid nodes, $\delta=10^{-6}$, and $L=512$, as described in the Supplemental Material.
