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
| `algebraic3d.py` | Detects the contacts of a packing (vertex–wall, vertex–face, edge–edge), writes them as polynomial equations in the scale *S*, the centres and the unit quaternions, and solves them to ~117 digits by mixed-precision Newton refinement. The kernel of the Jacobian tells whether *S* is fixed by the contacts (rigidity). `mpmath.findpoly` then finds an integer polynomial for *S*, and `sympy` turns degree ≤ 4 cases into radicals. |
| `closed_batch.py` | Runs `algebraic3d.py` over many catalogue records in parallel and compares the results with the catalogue's `closed_form_conjecture` column. |
| `certify_touch.py` | Exact check of a configuration whose pieces may **touch** (zero gap), in Q(√2) arithmetic: containment, and a separating plane for every pair. Interval-based certifiers that require a positive gap cannot accept these. |
| `round_touch.py` | Rounds a catalogue configuration to exact numbers at the exact closed-form scale and passes it to `certify_touch.py`. |
| `numfield.py`, `touchk.py` | The same, extended to multi-quadratic fields Q(√2, √3, √5, …) (e.g. dodecahedra and icosahedra). |
| `force_cert.py` | First-order local-optimality certificate: non-negative contact forces with zero net force and torque on every piece (Farkas' lemma), solved and checked in exact arithmetic. |

## Results (snapshot)

- `data/closed_forms/` — one JSON per record: contact counts, equation rank, kernel dimension, *S* to ~117 digits, minimal polynomial and closed form when found.
  Only records whose scale is fixed by their contacts are included (1,338 records in 25 piece/container pairs, as of v1.5.0; this includes improved configurations that the catalogue has accepted).
  A result published in an earlier version is kept as it was when a newer analysis does not replace it, so it may refer to an earlier configuration of the record.
- `RESULTS.tsv` — summary table of the above.
  - **880 closed forms** in v1.5.0. The breakdown below is for the 654 of v1.2.0: of these, **345 are not in the catalogue's `closed_form_conjecture` column** and 305 agree with it (3 more were not compared automatically, 1 differs because the catalogue's conjecture belongs to an earlier configuration). 636 are solved to 116–117 digits or more; 13 give 17–28 digits (configurations at a singular minimum of a contact-preserving family) and 5 fewer than 17. Counts recomputed for v1.2.0 on 2026-10-29 (not redone for later versions).
- `data/exact_touch/` — exact touching configurations and their checks (266 records EXACT-VALID at the exact closed-form scale; `summary.tsv` in Q(√2), `summary_k.tsv` in multi-quadratic fields).
- `data/exact_touch/force_summary.tsv` — force certificates: 44 strict local minima, 18 local minima up to sliding pieces, 132 first-order certificates where the second-order test is inconclusive.

## Changes

- **v1.5.0** (2026-11-28) — 270 more records (1,338 in total, 880 with closed forms), and many existing results recomputed. `algebraic3d.py`: the minimization over contact-preserving families now uses Newton steps with a numerical Hessian instead of steepest descent; when the full system stalls, it is re-solved with a set of independent equations chosen at the solved point; a polynomial found for *S* is accepted only if its root agrees with *S* to the trusted number of digits and a chance coincidence is unlikely. Some higher-degree polynomials in the data were found by lattice reduction (`poly_method` in the JSON file).
- **v1.4.0** (2026-11-11) — `algebraic3d.py` handles the snub cube, the snub dodecahedron and their duals: their vertices lie in a two-step field and are scaled by λ = 1/√D(θ), as in the catalogue's `certify_general.py`. Newton steps are rescaled by the residual before they are converted to double precision, and the finite-difference step is ε^(1/3); together these remove a ceiling of about 122 digits on *S*. `closed_batch.py improved` runs over your own configurations listed in `data/improved/index.tsv`. 22 existing results were recomputed at the higher precision (only `residual`, `recheck_diff` and `tol` changed). This release also contains the 24 closed forms that the v1.3.0 tag missed: the tag was placed one commit before them.

## Usage

Python ≥ 3.10 with `numpy`, `mpmath` and `sympy`.

```
python algebraic3d.py cubincub_n37          # downloads the record and solids into data/ on first use
python closed_batch.py unknown --jobs 8     # all records without a catalogue closed form
python algebraic3d.py cubincub_n29          # round_touch.py uses the record and closed form fetched/written here
python round_touch.py cubincub_n29          # exact touching check at the closed-form scale
python force_cert.py data/exact_touch/cubincub_n29.json
```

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
