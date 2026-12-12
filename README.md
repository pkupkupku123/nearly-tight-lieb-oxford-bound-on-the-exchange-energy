# Nearly Tight Lieb–Oxford Bound on the Exchange Energy

Minimal data and code for Ye Li's manuscript, *Nearly Tight Lieb–Oxford Bound
on the Exchange Energy*. The final rational certificate gives
**C\* ≤ 1.093478866**, hence the reported **C\* ≤ 1.0935**.

This repository supports Table I and the numerical construction and continuous
verification described in the Supplementary Material. It is independent of the
[previous PRA data repository](https://github.com/pkupkupku123/improvement-lieb-oxford-bound).
Mathematica notebooks and code are not included. The two-electron proof is
analytic; its illustrative Mathematica figure is outside this numerical package.

## Quick start

With Python 3.10–3.12, run from the repository root:

```sh
python reproduce.py
```

No third-party packages are needed. This checks SHA-256 hashes, the nine table
rows, exact control integrals and constant comparisons, and the complete
coverage recorded in all eight independent certificates' archived receipts.
It **audits stored verification records; it does not rerun the continuum proof**.

For independent exact kernel, rank, and receipt audits:

```sh
python -m pip install -r requirements.txt
python reproduce.py audit
```

To execute a fresh interior verification band and a small numerical optimization:

```sh
python reproduce.py smoke --dimension 2
python reproduce.py optimize --dimension 2 --grid 24 --rounds 1 --workers 1
```

To repeat the complete proof of the final bound on Linux/WSL:

```sh
python reproduce.py verify --dimension 128 --workers 8
```

Windows supports `--workers 1`; parallel verification requires Linux/WSL and
the `fork` multiprocessing method. Full verification is CPU-intensive. Repeating
optimization is unnecessary for checking the published rational witness.
Do not use `python -O`: assertions are part of the scientific checkers.

## Published results

All entries in the last column are rounded **upward** to five decimal places.
The finite-grid numerical objectives and exact rational claims are in
[`data/table_I.csv`](data/table_I.csv).

| Matrix dimension D | Verified upper bound |
| ---: | ---: |
| 0 | 1.24899 |
| 1 | 1.24899 |
| 2 | 1.18641 |
| 4 | 1.15852 |
| 8 | 1.12174 |
| 16 | 1.10278 |
| 32 | 1.09529 |
| 64 | 1.09379 |
| 128 | 1.09348 |

D=1 uses the D=0 witness embedded in the larger space, with actual Gram rank
zero. The other rows have their own certificates. Finite-grid objectives are
numerical results, not rigorous bounds or proofs of global optimality.

## Contents

- `data/`: the publication table, certificate index, and original source hashes.
- `scripts/`: the required optimization, construction, and exact verification code.
- `outputs/`: frozen optimized parameters, rational certificates, and compressed
  original verification records. Historical directory names preserve source identities.
- `results/`: newly generated output (ignored by Git).
- [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md): optimization, construction, and verification commands.
- [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md): parameter conventions and provenance.
- [`docs/VALIDATION.md`](docs/VALIDATION.md): release checks and their scope.
- [`CITATION.cff`](CITATION.cff): manuscript citation.

The original scientific code and JSON inputs are retained byte-for-byte; the
verification shards are losslessly compressed. The release entry points are
small portability helpers. Exploratory campaigns, cluster login/submission
helpers, large recomputable matrix caches, and manuscript drafts are omitted.
