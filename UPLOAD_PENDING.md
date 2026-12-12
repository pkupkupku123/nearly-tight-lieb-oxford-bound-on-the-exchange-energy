# Pending manual data upload

The source code, small data files, and reproduction instructions are uploaded.
The following 12 original large files still need to be added at their exact paths.
They are **not split into parts**. Until they are added, the repository is incomplete
and the full reproduction command will report missing files.

| Original path | Size |
| --- | ---: |
| `outputs/gram128_certify_20261205/affine_v2/certificate.json` | 6.05 MB |
| `outputs/gram128_certify_20261205/affine_v2/unpadded_candidate.json` | 6.05 MB |
| `outputs/gram128_certify_20261205/affine_v2/verification_records.zip` | 6.70 MB |
| `outputs/gram128_multistart_20261204/continue_affine/evaluation/kernel.json` | 6.32 MB |
| `outputs/gram_dimension_20261202/D064/active_v3/certificate.json` | 2.45 MB |
| `outputs/gram_dimension_20261202/D128/active_v5/certificate.json` | 8.71 MB |
| `outputs/gram_dimension_20261202/D128/active_v5/selected.json` | 6.59 MB |
| `outputs/gram_highdim_20261204/D064/affine_v2/certificate.json` | 2.25 MB |
| `outputs/gram_highdim_20261204/D064/affine_v2/unpadded_candidate.json` | 2.25 MB |
| `outputs/gram_highdim_20261204/D064/affine_v2/verification_records.zip` | 5.78 MB |
| `outputs/gram_highdim_20261204/D128/affine_v1/certificate.json` | 7.04 MB |
| `outputs/gram_highdim_20261204/D128/affine_v2/certificate.json` | 7.36 MB |

After adding them, run `python reproduce.py`. This verifies the original release
manifest and all archived result checks. Remove this temporary status file once
the upload and check have succeeded. No Mathematica files are part of the package.
