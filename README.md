# zerogap-packing

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23630728.svg)](https://doi.org/10.5281/zenodo.23630728)

Exact contact analysis for packings of convex polyhedra in convex polyhedral containers:
closed forms of the container scale, exact verification of touching configurations, and first-order local-optimality certificates.

Author: **Hirotaka Nakano** ([konoha-ily2](https://github.com/konoha-ily2))
First published: 2026-10 (see the commit history for exact dates)

The records analysed here come from the [Polyhedra in Polyhedra](https://github.com/alejandrozu/platonic-packing) catalogue (MIT License).
Their coordinates and the exact solid definitions (`src/solids_exact.json`) are downloaded at run time and are not redistributed here.
Code comments are in Japanese.

## What it does

| Script | Purpose |
|---|---|
| `algebraic3d.py` | Detects the contacts of a packing (vertex–wall, vertex–face, edge–edge), writes them as polynomial equations in the scale *S*, the centres and the unit quaternions, and solves them to ~117 digits by mixed-precision Newton refinement. The kernel of the Jacobian tells whether *S* is fixed by the contacts (rigidity). `mpmath.findpoly` then finds an integer polynomial for *S*, and `sympy` turns degree ≤ 4 cases into radicals. A polynomial is a candidate that matches the high-precision value (see the acceptance check below), not a proof. |
| `closed_batch.py` | Runs `algebraic3d.py` over many catalogue records in parallel and compares the results with the catalogue's `closed_form_conjecture` column. Exits with code 1 if a child run fails or times out. |
| `certify_touch.py` | Exact check of a configuration whose pieces may **touch** (zero gap), in Q(√2) arithmetic: containment, and a separating plane for every pair. Interval-based certifiers that require a positive gap cannot accept these. It also checks the solid definitions exactly (convex, every edge on exactly two faces, V − E + F = 2) and that the number of pieces matches `n` and the record ID. |
| `round_touch.py` | Rounds a catalogue configuration to exact numbers at the exact closed-form scale and passes it to `certify_touch.py`. |
| `numfield.py`, `touchk.py` | The same, extended to multi-quadratic fields Q(√2, √3, √5, …) (e.g. dodecahedra and icosahedra). `touchk.py --recheck [DIR]` re-checks every configuration file in `data/exact_touch/` (exit code 1 if any fails). |
| `force_cert.py` | First-order local-optimality certificate: non-negative contact forces with zero net force and torque on every piece (Farkas' lemma), solved and checked in exact arithmetic. The configuration is first checked with `certify_touch.py`; no certificate is produced for an invalid one. |

## Results (snapshot)

- `data/closed_forms/` — one JSON per record: contact counts, equation rank, kernel dimension, *S* to ~117 digits, minimal polynomial and closed form when found.
  A closed form is an algebraic number that agrees with the high-precision value of *S*; it is accepted only if the nearest root of its polynomial agrees with *S* to the trusted number of digits minus 2, and log10 E = (degree + 1)·log10(2H + 1) − (agreeing digits) < −10 (H: largest coefficient), so that a chance coincidence is unlikely. It is not a proof that *S* equals that number.
  Polynomials that fail this check are kept under `poly_unaccepted` (22 records, see v1.5.1 below).
  Only records whose scale is fixed by their contacts are included (1,338 records in 25 piece/container pairs, as of v1.5.0; this includes improved configurations that the catalogue has accepted).
  A result published in an earlier version is kept as it was when a newer analysis does not replace it, so it may refer to an earlier configuration of the record.
- `RESULTS.tsv` — summary table of the above.
  - **875 closed forms** in v1.5.1 (880 in v1.5.0). The breakdown below is for the 654 of v1.2.0: of these, **345 are not in the catalogue's `closed_form_conjecture` column** and 305 agree with it (3 more were not compared automatically, 1 differs because the catalogue's conjecture belongs to an earlier configuration). 636 are solved to 116–117 digits or more; 13 give 17–28 digits (configurations at a singular minimum of a contact-preserving family) and 5 fewer than 17. Counts recomputed for v1.2.0 on 2026-10-29 (not redone for later versions).
- `data/exact_touch/` — exact touching configurations and their checks (265 records EXACT-VALID at the exact closed-form scale; `summary.tsv` in Q(√2), `summary_k.tsv` in multi-quadratic fields).
- `data/exact_touch/force_summary.tsv` — force certificates: 44 strict local minima, 18 local minima up to sliding pieces, 132 first-order certificates where the second-order test is inconclusive.
  "Strict" is a statement about the pieces that carry contact force; pieces that carry none are not constrained by the certificate. In 7 of the 44 records only some pieces carry force (e.g. 2 of the 5 in `tetintet_n05`), so the configuration as a whole is not a strict local minimum there. The force values λ are not stored.

## Changes

- **v1.5.1** (2026-12-01) — Corrections after a review of v1.5.0. (1) 22 polynomials in `data/closed_forms/` that were added before v1.5.0 without the acceptance check do not pass it; they are moved from `poly`/`closed_form` to `poly_unaccepted` and removed from the `closed_form` column of `RESULTS.tsv`. Five of them (`cubincub_n69`–`n73`, √2/2 + 4) agree to 15 of 16 digits with log10 E = −9.6, just short of the threshold; they will be re-solved at higher precision later. The other 17 are degree 9–18 polynomials at 15–27 digits and are likely spurious. (2) Nine files in `data/exact_touch/` were configurations whose rounding had failed (overlap or protrusion; already marked as failed in `summary.tsv`/`summary_k.tsv`); they are removed, and the summary row of `octintet_n31`, whose configuration file is not included, is dropped. All 265 remaining files pass `touchk.py --recheck`. (3) `certify_touch.py` checks the solid definitions exactly and the piece count against `n` and the record ID, and rejects an empty configuration; `force_cert.py` refuses a configuration that fails `certify_touch.py` (before, a far-away or overlapping piece could still get a certificate); `round_touch.py` and `touchk.py` no longer write a configuration that fails the check, and they and `closed_batch.py` return a non-zero exit code on failure. (4) The README now states that closed forms are high-precision candidates with an acceptance check, and that "strict" refers to the pieces that carry force; `scipy` is listed as a dependency.
- **v1.5.0** (2026-11-28) — 270 more records (1,338 in total, 880 with closed forms), and many existing results recomputed. `algebraic3d.py`: the minimization over contact-preserving families now uses Newton steps with a numerical Hessian instead of steepest descent; when the full system stalls, it is re-solved with a set of independent equations chosen at the solved point; a polynomial found for *S* is accepted only if its root agrees with *S* to the trusted number of digits and a chance coincidence is unlikely. Some higher-degree polynomials in the data were found by lattice reduction (`poly_method` in the JSON file).
- **v1.4.0** (2026-11-11) — `algebraic3d.py` handles the snub cube, the snub dodecahedron and their duals: their vertices lie in a two-step field and are scaled by λ = 1/√D(θ), as in the catalogue's `certify_general.py`. Newton steps are rescaled by the residual before they are converted to double precision, and the finite-difference step is ε^(1/3); together these remove a ceiling of about 122 digits on *S*. `closed_batch.py improved` runs over your own configurations listed in `data/improved/index.tsv`. 22 existing results were recomputed at the higher precision (only `residual`, `recheck_diff` and `tol` changed). This release also contains the 24 closed forms that the v1.3.0 tag missed: the tag was placed one commit before them.

## Usage

Python ≥ 3.10 with `numpy`, `mpmath`, `sympy` and `scipy` (`scipy` is used by `force_cert.py`).

```
python algebraic3d.py cubincub_n37          # downloads the record and solids into data/ on first use
python closed_batch.py unknown --jobs 8     # all records without a catalogue closed form
python algebraic3d.py cubincub_n29          # round_touch.py uses the record and closed form fetched/written here
python round_touch.py cubincub_n29          # exact touching check at the closed-form scale
python force_cert.py data/exact_touch/cubincub_n29.json
python touchk.py --recheck data/exact_touch   # re-check all exact configurations (exit code 1 on any failure)
```

The single-record commands exit with code 0 only when the check succeeds (`round_touch.py`, `touchk.py`: EXACT-VALID; `force_cert.py`: a strict local minimum or a local minimum up to sliding pieces).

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
