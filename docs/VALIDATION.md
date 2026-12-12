# Validation scope

The release separates four operations:

1. `check`: file integrity, table consistency, exact integrals and constant
   comparisons, and exhaustive coverage of the **archived** verification records.
2. `audit`: independent exact Gram/Fourier algebra, rank, moments, source
   identity, and receipt coverage checks using the frozen scientific audits.
3. `smoke`: fresh verification of one interior band of a published certificate.
4. `verify`: a fresh, complete continuous-domain verification, optionally resumed
   from separately generated receipts.

Neither `check` nor `audit` is described as a newly repeated full-domain proof.
The original full-domain verification reports are included for every published
certificate. The rational certificate is independently checkable without
repeating the optimizer. A finite-grid optimization or a newly constructed
candidate alone is not a rigorous bound.

Release test results and environment versions are recorded in
`release_validation.json`. Expensive production searches and all full-domain
traversals are not repeated merely to package an existing verified witness.

This package covers the main publication table. It does not claim to archive
every exploratory scale search, unsuccessful candidate, or symbolic derivation.
The two-electron argument and the Mathematica illustration remain in the
manuscript and its Supplementary Material.
