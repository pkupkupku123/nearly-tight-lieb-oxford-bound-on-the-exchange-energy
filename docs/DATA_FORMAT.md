# Data format and provenance

`data/summary.json` maps each manuscript row to its certificate, verification
report, compressed shard records, exact claim, numerical objective, and upward
rounded table value. D=0 and D=1 share one certificate. Only the final winning
D=128 certificate supports the reported 1.093478866 bound; older D=128 files
are retained solely as optimizer initialization and grid dependencies.

## Rational witness

Each final `certificate.json` uses `exchange-full-gram-affine-g-v1`:

- `specs`: common scale and monomial powers `(beta,m)`.
- `factors`: nonnegative rational weights and rational feature vectors. These
  represent the PSD matrix as a sum of weighted outer products.
- `terms`: collected rational kernel coefficients, independently rederived by
  the exact audit from `factors` and `specs`.
- `edges / coordinate_scale`: rational grid nodes.
- `g_values / g_scale`: rational nodal values of a piecewise-affine function g.
- `tail_bound`: the exact constant M controlling the extension.
- `integral`: the exact value of M*delta^2/2 + integral[x*g(x) dx].
- `claimed_constant`: rational C satisfying C^3 >= (27*pi/2)*integral,
  using the exact rational upper bound on pi in `scalar_exact.py`.

The stored control is h(x)=x^3*g(x), and the manuscript's f is x^3*h(x).
At the origin the verifier uses h=M*x^3; beyond the final cutoff it uses h=0.
The verifier checks the cross-region bounds and all interior rectangles.

Strings such as `"546739433/500000000"` are exact rationals. JSON decimal
fields named `numerical`, `nodal_constant`, or `constant_approx` are convenience
approximations and do not replace the rational fields.

## Optimized parameters

Low-dimensional `selected.json` files and high-dimensional source certificates
contain the optimized Laguerre directions, weights, and/or their rationalized
counterparts. The final D=128 numerical candidate is under
`outputs/gram128_multistart_20261204/continue_affine/candidate.json`; its rational
kernel and dense control are in the adjacent `evaluation/` directory.
Both the raw-monomial and Laguerre forms needed by the original numerical
algorithms are retained.

## Provenance

Scientific source files and JSON data are copied byte-for-byte.
`data/source_sha256.json` records their original SHA-256 hashes.
`MANIFEST.json` covers all release files other than itself and generated output.
Each `verification_records.zip` contains the original JSON verification shards
without content changes. Quick checking reads them directly; `audit` extracts
them when needed by the unchanged original audit programs.

Some original metadata contains absolute production filesystem paths. These
are historical provenance strings, not required mount points. The audit
resolves their `outputs/...` suffix within this repository. No cluster login,
submission script, credential, private notebook, or manuscript source is needed.
