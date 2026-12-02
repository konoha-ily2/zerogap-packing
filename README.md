# zerogap-packing

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23630728.svg)](https://doi.org/10.5281/zenodo.23630728)

Exact contact analysis for packings of convex polyhedra in convex polyhedral containers:
closed-form candidates for the container scale, exact verification of touching configurations, and first-order local-optimality certificates.

Author: **Hirotaka Nakano** ([konoha-ily2](https://github.com/konoha-ily2))
First published: 2026-10 (see the commit history for exact dates)

The records analysed here come from the [Polyhedra in Polyhedra](https://github.com/alejandrozu/platonic-packing) catalogue (MIT License).
Their coordinates and the exact solid definitions (`src/solids_exact.json`) are downloaded at run time and are not redistributed here (see [Catalogue version](#catalogue-version)).
Code comments are in Japanese.

## The problem

A record of the catalogue places *n* copies of a convex polyhedron (the *piece*, at a fixed standard size) inside a convex polyhedral *container* scaled by a factor *S*.
The pieces may touch but must not overlap or stick out of the container.
Each piece is described by its centre (3 numbers) and its rotation (a unit quaternion, 4 numbers).
The goal is the smallest *S*; the catalogue holds the best configuration found so far for each piece/container pair and each *n* (e.g. `cubincub_n29`: 29 cubes in a cube).

This repository does not search for better packings. It takes a given configuration and asks:

1. Which pieces touch each other or the walls, and is *S* fixed by these contacts alone? If so, what is *S* to ~117 digits, and is it a recognisable algebraic number?
2. Is the configuration, rounded to exact numbers at that scale, a valid packing when checked exactly (touching allowed)?
3. Can the container be shrunk by moving the pieces a little? If a set of contact forces in balance exists, it cannot, to first order.

### What is exact and what is not

| Result | How it is obtained | Status |
|---|---|---|
| Contacts, rigidity, *S* to ~117 digits | floating point and high-precision Newton refinement | numerical |
| Polynomial and closed form for *S* | integer relation found by `mpmath.findpoly`, accepted by the check below | **candidate**, not a proof that *S* equals it |
| Touching configuration at the closed-form scale (`EXACT-VALID`) | exact arithmetic in Q(√2) or Q(√2, √3, √5, …) | exact, for that configuration at that scale |
| Force certificate | exact arithmetic | exact first-order (and, where stated, second-order) statement about that configuration; local, not global |

So an exact check confirms a configuration *at* the candidate scale; it does not prove that the candidate is the true optimum, nor that no better configuration exists.

## What it does

| Script | Input → output | Purpose |
|---|---|---|
| `algebraic3d.py` | catalogue record ID → `data/closed_forms/<ID>.json` | Detects the contacts of a packing (vertex–wall, vertex–face, edge–edge), writes them as polynomial equations in *S*, the centres and the quaternions, and solves them to ~117 digits by Newton's method (double-precision Jacobian, high-precision residual). The directions in which the pieces can move while keeping every contact (the kernel of the Jacobian) tell whether *S* is fixed by the contacts (*rigidity*). `mpmath.findpoly` then looks for an integer polynomial with *S* as a root, and `sympy` turns degree ≤ 4 cases into radicals. |
| `closed_batch.py` | a set of record IDs → `data/closed_forms/`, logs in `data/logs/` | Runs `algebraic3d.py` over many records in parallel and compares the results with the catalogue's `closed_form_conjecture` column (the catalogue's own conjectured closed forms). |
| `certify_touch.py` | exact configuration → valid / invalid | Exact check of a configuration whose pieces may **touch** (zero gap), in Q(√2) arithmetic: every piece inside the container, and a separating plane for every pair of pieces. Interval-based certifiers that require a positive gap cannot accept these. It also checks the solid definitions exactly (convex, every edge on exactly two faces, V − E + F = 2) and that the number of pieces matches `n` and the record ID. |
| `round_touch.py` | record ID → `data/exact_touch/<ID>.json` | Rounds a catalogue configuration to exact numbers at the closed-form scale and passes it to `certify_touch.py`. Writes the file only if the check passes. |
| `numfield.py`, `touchk.py` | the same | The same, extended to multi-quadratic fields Q(√2, √3, √5, …) (e.g. dodecahedra and icosahedra). `touchk.py --recheck [DIR]` re-checks every configuration file in `data/exact_touch/`. |
| `force_cert.py` | exact configuration → verdict | First-order local-optimality certificate: non-negative contact forces with zero net force and torque on every piece and positive work on the walls. By Farkas' lemma, such forces exist exactly when no small motion of the pieces shrinks the container to first order. The forces are solved and checked in exact arithmetic; a second-order test then looks at the motions that the first-order test leaves open. The configuration is first checked with `certify_touch.py`; no certificate is produced for an invalid one. |

## Results (snapshot)

- `data/closed_forms/` — one JSON per record: contact counts, equation rank, kernel dimension, *S* to ~117 digits, polynomial and closed form when found and accepted.
  Only records whose scale is fixed by their contacts are included (1,337 records in 25 piece/container pairs; this includes improved configurations that the catalogue has accepted).
  A result published in an earlier version is kept as it was when a newer analysis does not replace it, so it may refer to an earlier configuration of the record.
- `RESULTS.tsv` — summary table of the above. **875 closed forms** in v1.5.1 and v1.5.2 (880 in v1.5.0); 874 in v1.5.3.
  The breakdown below is for the 654 of v1.2.0 and was not redone for later versions: **345 are not in the catalogue's `closed_form_conjecture` column** and 305 agree with it (3 more were not compared automatically, 1 differs because the catalogue's conjecture belongs to an earlier configuration). 636 are solved to 116–117 digits or more; 13 give 17–28 digits (configurations at a singular minimum of a contact-preserving family) and 5 fewer than 17.
- `data/exact_touch/` — exact touching configurations and their checks (265 records EXACT-VALID at the closed-form scale; `summary.tsv` in Q(√2), `summary_k.tsv` in multi-quadratic fields).
- `data/exact_touch/force_summary.tsv` — force certificates: 44 strict, 18 local minima up to sliding pieces, 132 first-order certificates where the second-order test is inconclusive.
  "Strict" means: however the **pieces that carry contact force** are moved a little, every valid configuration reached has *S* strictly larger than the certified *S*\*. Pieces that carry no force are not constrained by the certificate and may be free to move. In 7 of the 44 records only some pieces carry force (e.g. 2 of the 5 in `tetintet_n05`), so the configuration as a whole is not a strict local minimum there. The force values λ are not stored.

### Acceptance check for a polynomial

`findpoly` will find *some* integer polynomial close to any number if the degree and coefficients are allowed to grow, so a polynomial is kept only if it passes two tests:

1. **Estimated digits.** Each record is solved twice, the second time from a starting point moved by about 10⁻⁹. The error of *S* is estimated as the largest of the two final residuals, the difference between the two solutions, and (for contact-preserving families) the gradient left after minimising over the family; the *estimated number of digits* is −log10(error) − 3.
   This is a stability estimate, **not an upper bound on the error**: it is not guaranteed by interval arithmetic, and for an ill-conditioned system both solves could end at the same wrong solution.
   The nearest root of the polynomial must agree with *S* to at least the estimated digits minus 2.
2. **Chance coincidence.** There are (2H + 1)^(d+1) integer polynomials of degree ≤ *d* with coefficients of absolute value ≤ *H*. If *S* were a random number, the expected number of them with a root agreeing with *S* to *k* digits is roughly E = (2H + 1)^(d+1) · 10^(−k), i.e.
   log10 E = (d + 1)·log10(2H + 1) − k.
   Here *d* is the degree and *H* the largest absolute coefficient of the polynomial that was found, and *k* is the number of digits to which its nearest root agrees with *S*.
   The polynomial is accepted only if log10 E < −10. This is a heuristic count (it ignores how the roots of such polynomials are distributed), and the margin of 10 orders of magnitude is a chosen safety factor, not a derived bound.

A polynomial found in a `--quick` run (60 digits, no second solve) is a screening result only. It is not published as a closed form until `closed_batch.py confirm` has re-run the record at full precision and the polynomial passes the check above.
Polynomials that fail the check are kept under `poly_unaccepted` in the JSON file, with their agreeing digits and log10 E (22 records, see v1.5.1 below).

### Terms

- **Unit quaternion**: four numbers (a, b, c, d) with a² + b² + c² + d² = 1 that describe a rotation in 3-D.
- **Kernel of the Jacobian**: the small movements of all pieces (and of the container scale) that keep every listed contact equation satisfied to first order; if *S* does not change along any of them, *S* is fixed by the contacts.
- **Multi-quadratic field**: Q(√2, √3, √5, …), the numbers a + b√2 + c√3 + … with rational a, b, c, …; it is closed under + − × ÷, so the checks can be done exactly.
- **Farkas' lemma**: for a system of linear inequalities, either some combination of them with non-negative weights gives a contradiction, or a solution exists. Here the weights are the contact forces: if they exist, no first-order motion shrinks the container; if they do not, such a motion exists.

### What `force_cert.py` tests

Each contact has a gap g_j ≥ 0, expanded to first order in the motion of the pieces involved and in the change of the container scale *S*. A first-order certificate is a set of forces λ_j ≥ 0 such that Σ_j λ_j ∇g_j balances every piece (zero net force and torque) and equals the work done on the walls (the coefficient of *S*, normalised to 1); then every motion that keeps all g_j ≥ 0 to first order has Δ*S* ≥ 0. The forces are found by linear programming and then re-solved and checked in exact arithmetic.
For the second-order test λ is held fixed, and the quadratic form −Σ_j λ_j q_j (q_j: the second-order part of g_j) is evaluated on the motions of the force-carrying pieces that keep the first-order conditions. If it is positive definite there, the verdict is strict (exit code 0); if it is only semi-definite and the remaining directions are pure translations of pieces, the verdict is local minimum up to sliding pieces (also 0); otherwise only the first-order result stands (exit code 2).
Contacts in a degenerate position (a vertex on an edge or on the boundary of a face, parallel edges) are left out, which only weakens the conditions, so a certificate that passes is still valid.

## Changes

- **v1.5.3** (2026-12-02) — README fixes after a second first-reader review. "Strict" is stated as `force_cert.py` tests it: for the pieces that carry force, every valid configuration nearby has *S* larger than *S*\*. "Trusted digits" is renamed "estimated digits" and stated not to be an error bound. Added: a short glossary, a summary of the force test, how *H*, *d* and *k* are fixed, the tag in the clone command, PowerShell steps, and `CATALOGUE_REF` in the worked example. A `--quick` polynomial is no longer published as a closed form: `octinoct_n54` (35/8 from a 60-digit run) did not survive `closed_batch.py confirm` (at 120 digits its contacts do not fix *S*; *S* = 4.3749955…, not 35/8), so it is withdrawn from `data/closed_forms/` and `RESULTS.tsv` (875 → 874).
- **v1.5.2** (2026-12-02) — README and reproducibility, after a first-reader review. The README now states the problem, what is exact and what is a candidate, the acceptance check in detail, and set-up steps; the exit codes are listed in full. `closed_batch.py` downloads the catalogue's `records/SUMMARY.csv` when it is missing (before, it failed on a fresh clone). The catalogue version can be fixed with the environment variable `CATALOGUE_REF`. No data changed.
- **v1.5.1** (2026-12-01) — Corrections after a review of v1.5.0. (1) 22 polynomials in `data/closed_forms/` that were added before v1.5.0 without the acceptance check do not pass it; they are moved to `poly_unaccepted`. Five of them (`cubincub_n69`–`n73`, √2/2 + 4) had a closed form, which is removed from the `closed_form` column of `RESULTS.tsv` (880 → 875); they agree to 15 of 16 digits with log10 E = −9.6, just short of the threshold, and will be re-solved at higher precision later. The other 17 are degree 9–18 polynomials without a closed form, at 11–22 agreeing digits with log10 E between −0.1 and +5.4: a random number would be expected to have relations like these, so they carry no evidence and are likely spurious. (2) Nine files in `data/exact_touch/` were configurations whose rounding had failed (overlap or protrusion; already marked as failed in `summary.tsv`/`summary_k.tsv`); they are removed, and the summary row of `octintet_n31`, whose configuration file is not included, is dropped. All 265 remaining files pass `touchk.py --recheck`. (3) `certify_touch.py` checks the solid definitions exactly and the piece count against `n` and the record ID, and rejects an empty configuration; `force_cert.py` refuses a configuration that fails `certify_touch.py` (before, a far-away or overlapping piece could still get a certificate); `round_touch.py` and `touchk.py` no longer write a configuration that fails the check, and they and `closed_batch.py` return a non-zero exit code on failure. (4) The README now states that closed forms are high-precision candidates with an acceptance check, and that "strict" refers to the pieces that carry force; `scipy` is listed as a dependency.
- **v1.5.0** (2026-11-28) — 270 more records (1,338 in total, 880 with closed forms), and many existing results recomputed. `algebraic3d.py`: the minimization over contact-preserving families now uses Newton steps with a numerical Hessian instead of steepest descent; when the full system stalls, it is re-solved with a set of independent equations chosen at the solved point; a polynomial found for *S* is accepted only if its root agrees with *S* to the trusted number of digits and a chance coincidence is unlikely. Some higher-degree polynomials in the data were found by lattice reduction (`poly_method` in the JSON file).
- **v1.4.0** (2026-11-11) — `algebraic3d.py` handles the snub cube, the snub dodecahedron and their duals: their vertices lie in a two-step field and are scaled by λ = 1/√D(θ), as in the catalogue's `certify_general.py`. Newton steps are rescaled by the residual before they are converted to double precision, and the finite-difference step is ε^(1/3); together these remove a ceiling of about 122 digits on *S*. `closed_batch.py improved` runs over your own configurations listed in `data/improved/index.tsv`. 22 existing results were recomputed at the higher precision (only `residual`, `recheck_diff` and `tol` changed). This release also contains the 24 closed forms that the v1.3.0 tag missed: the tag was placed one commit before them.

## Usage

### Set-up

Python ≥ 3.10. Tested with Python 3.10.5, numpy 2.2.6, mpmath 1.3.0, sympy 1.14.0 and scipy 1.15.3 (`scipy` is used by `force_cert.py`). An internet connection is needed the first time a record is used.

Clone the tag that matches this README (`v1.5.3`).

Linux / macOS:

```bash
git clone --branch v1.5.3 --depth 1 https://github.com/konoha-ily2/zerogap-packing.git
cd zerogap-packing
python -m venv .venv
source .venv/bin/activate
pip install numpy==2.2.6 mpmath==1.3.0 sympy==1.14.0 scipy==1.15.3
```

Windows (PowerShell):

```powershell
git clone --branch v1.5.3 --depth 1 https://github.com/konoha-ily2/zerogap-packing.git
cd zerogap-packing
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy==2.2.6 mpmath==1.3.0 sympy==1.14.0 scipy==1.15.3
```

The scripts find `data/` next to themselves, so they can be run from any directory.

### A worked example

```
python algebraic3d.py cubincub_n29
python round_touch.py cubincub_n29
python force_cert.py data/exact_touch/cubincub_n29.json
```

To fix the catalogue version (the commit hash here is only an example), set `CATALOGUE_REF` first (see [Catalogue version](#catalogue-version)):

```bash
CATALOGUE_REF=e01f6405db7a python algebraic3d.py cubincub_n29
```

1. `algebraic3d.py` downloads the record to `data/records/cubincub/cubincub_n29.json` and the solids to `data/src/solids_exact.json` (once; later runs reuse them), solves the contact equations and writes `data/closed_forms/cubincub_n29.json`, replacing the copy shipped in this repository. It takes about 15 seconds for this record; large records can take an hour.
2. `round_touch.py` reads both files, rounds the configuration at the closed-form scale, checks it exactly and, if it is `EXACT-VALID`, writes `data/exact_touch/cubincub_n29.json`. It prints one line with the verdict.
3. `force_cert.py` looks for contact forces. For this record it prints `FIRST-ORDER-CERTIFIED` and ends with exit code 2: the first-order certificate exists but the second-order test is inconclusive.

For a record whose closed form lies in a multi-quadratic field (dodecahedra, icosahedra, …), use `touchk.py <ID>` in place of `round_touch.py`, and add `--k` to `force_cert.py`.

### Batches

```
python closed_batch.py unknown --jobs 8       # records with an empty closed_form_conjecture column
python touchk.py --recheck data/exact_touch   # re-check all exact configurations
```

`closed_batch.py` takes one of `known` (records whose `closed_form_conjecture` column in the catalogue's `records/SUMMARY.csv` is filled; the results are compared with it), `unknown` (records where that column is empty), `confirm` (re-run at full precision the records where a `--quick` run found a polynomial) or a list of record IDs. Options: `--jobs N` (parallel runs, default CPU count − 4), `--redo` (re-run records already in `data/closed_forms/`), `--quick` (60 digits, no second solve; for screening), `--timeout SEC` (per record, default 3600), `--name NAME` (name of the summary `data/logs/batch_NAME.tsv`). `known` and `unknown` cover over a thousand records each and take many hours.

### Exit codes

| Script | 0 | non-zero |
|---|---|---|
| `round_touch.py <ID>`, `touchk.py <ID>` | EXACT-VALID | 1: the check failed (nothing is written) |
| `touchk.py --recheck`, `closed_batch.py` | every file / run succeeded | 1: a failure, a time-out, or nothing to do |
| `force_cert.py <file>` | strict local minimum for the pieces that carry force (see above), or local minimum up to sliding pieces | 2: first-order certificate only; 1: no force found (the contacts used allow a first-order shrinking motion); 3: undecided (floating point and exact arithmetic disagree); 4: the configuration itself is invalid |

### Catalogue version

Records and solids are downloaded from `https://raw.githubusercontent.com/alejandrozu/platonic-packing/<ref>/`, where `<ref>` is `main` unless the environment variable `CATALOGUE_REF` is set to a commit or tag:

```
CATALOGUE_REF=e01f6405db7a python algebraic3d.py cubincub_n29     # PowerShell: $env:CATALOGUE_REF = "e01f6405db7a"
```

Downloaded files are cached in `data/records/` and `data/src/` and are not fetched again; delete them to fetch another version.
The catalogue changes as records improve, so the latest `main` may hold a different configuration from the one a published result was computed from. The results in this repository were computed against the catalogue as it was at the time (dates in Changes); the exact catalogue commit was not recorded for them.

## Citation

If you use these results or methods, please cite this repository (see `CITATION.cff`):

> Hirotaka Nakano. *zerogap-packing: exact contact analysis, closed forms and local-optimality certificates for polyhedral packings.* Zenodo. https://doi.org/10.5281/zenodo.23630728

This DOI always resolves to the latest version; v1.0.0 is https://doi.org/10.5281/zenodo.23630729.

## License

MIT (see `LICENSE`).

The exact configurations in `data/exact_touch/` are roundings of catalogue records, which are distributed under the MIT License,
Copyright (c) 2026 Yohei Nakajima (soft-to-rigid-packing: method, simulator, tightening and checker design),
Copyright (c) 2026 Alejandro Zarzuelo (generalization to Platonic solids in Platonic containers).
The `source` field of each file names the record it was derived from.
