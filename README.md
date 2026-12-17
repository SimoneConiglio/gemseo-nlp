# gemseo-nlp

[![tests](https://github.com/SimoneConiglio/gemseo-nlp/actions/workflows/tests.yml/badge.svg)](https://github.com/SimoneConiglio/gemseo-nlp/actions/workflows/tests.yml)
[![docs](https://github.com/SimoneConiglio/gemseo-nlp/actions/workflows/docs.yml/badge.svg)](https://simoneconiglio.github.io/gemseo-nlp/)

Scalable gradient-based local NLP solvers for [GEMSEO](https://gemseo.org) 6.3: IPOPT with a limited-memory Hessian and sparse constraint Jacobians, plus SciPy trust-constr. Linear constraints are detected and their Jacobians are evaluated only once.

GEMSEO 6.3 has no built-in local solver that both scales to hundreds or thousands of variables and constraints and handles nonlinear equality constraints:

- SLSQP is dense (O(n²) memory, O(n³) time);
- L-BFGS-B handles bounds only;
- MMA handles inequality constraints only;
- the Augmented Lagrangian is slow and fragile.

This plugin fills that gap.

**Documentation:** <https://simoneconiglio.github.io/gemseo-nlp/>, built with Sphinx from [`docs/`](docs/). To build it locally: `pip install -e ".[docs]" && sphinx-build -b html docs docs/_build/html`.

See [`docs/REPORT.md`](docs/REPORT.md) for the benchmark (2,133 runs) and [`docs/REVIEW.md`](docs/REVIEW.md) for the review of existing solvers.

## Algorithms

| GEMSEO name | Backend | Method | When to use |
|---|---|---|---|
| `IPOPT_LM` | IPOPT via `cyipopt` (low-level interface) | interior point, L-BFGS Hessian, sparse KKT | default for large problems with general constraints |
| `TRUST_CONSTR` | SciPy `trust-constr` | Byrd–Omojokun SQP / barrier trust region, dense BFGS | small/medium problems; linear constraints become `LinearConstraint` |

Both algorithms handle bounds, equality and inequality constraints, and require gradients.

For **Uno**, use the GEMSEO plugin that ships with Uno itself (`unopy.gemseo`, on Uno's main branch, not yet in a PyPI release). An exploratory Uno wrapper used for the benchmark report was removed from gemseo-nlp; the branch `spike-2026-12` keeps it.

### What the wrappers do

- **One stacked constraint block** `c_L ≤ c(x) ≤ c_U`, following GEMSEO's `g(x) ≤ 0` convention, with a COO Jacobian structure.
- **Linear constraints:** constraints whose original function is an `MDOLinearFunction` go first. Their Jacobian is read once at the starting point and never evaluated again. IPOPT gets `jac_c_constant` / `jac_d_constant` when all equality or inequality constraints are linear.
- **Sparse Jacobians stay sparse.** Without `_SUPPORT_SPARSE_JACOBIAN = True`, GEMSEO converts them to dense arrays, which made IPOPT about 90× slower at n = 3000. Return SciPy sparse Jacobians from your functions to benefit; the sparsity pattern at the starting point is assumed to stay fixed, and the wrapper raises an error if it changes.
- **The solver's own KKT test decides when to stop.** GEMSEO's `ftol_*` / `xtol_*` criteria default to 0 (off) here. GEMSEO's SciPy algorithms set them to 1e-9, which stopped L-BFGS-B early in the benchmark.
- **`eq_tolerance` defaults to 1e-6.** GEMSEO's generic default is 1e-2.
- **Bounds:** iterates are projected onto the bounds, and IPOPT's `bound_relax_factor` is 0, because GEMSEO rejects points outside the design space.
- **GEMSEO's stop signals** (`max_iter`, `max_time`, ...) raised inside solver callbacks are re-raised cleanly.

## Installation (pip only, no conda / Anaconda)

```bash
pip install -e ".[test]"         # TRUST_CONSTR: GEMSEO and SciPy wheels for Linux, macOS and Windows
```

IPOPT_LM also needs `cyipopt`. PyPI has cyipopt only as source code, with no wheels and no IPOPT binaries. So install IPOPT itself without conda, then let pip compile cyipopt against it. CI tests all three routes:

| OS | IPOPT from | Commands | IPOPT version in CI |
|---|---|---|---|
| Linux (Debian/Ubuntu) | apt | `sudo apt-get install coinor-libipopt-dev liblapack-dev libblas-dev pkg-config` then `pip install -e ".[ipopt]"` | 3.11.9 (distribution package) |
| macOS | Homebrew | `brew install ipopt pkg-config` then `pip install -e ".[ipopt]"` | 3.14.20 |
| Windows | official COIN-OR binaries | see below | 3.14.20 |

**Windows:**
1. Download `Ipopt-<version>-win64-msvs2022-md.zip` from <https://github.com/coin-or/Ipopt/releases> and unzip it.
2. Set `IPOPTWINDIR` to the unzipped folder (the one that contains `bin`, `include` and `lib`), then build:
   ```bat
   set IPOPTWINDIR=C:\path\to\Ipopt-3.14.20-win64-msvs2022-md
   pip install -e ".[ipopt]"
   ```
   This needs the Microsoft C++ Build Tools.
3. Keep `IPOPTWINDIR` set when running. gemseo-nlp then registers `%IPOPTWINDIR%\bin` with `os.add_dll_directory` before importing cyipopt; Python ≥ 3.8 no longer uses PATH for those DLLs. To use cyipopt directly, call `gemseo_nlp.ipopt.import_cyipopt()`.

**Notes:**
- On Linux, a newer IPOPT than the distribution's can be built from source with [coinbrew](https://github.com/coin-or/coinbrew) and found through `PKG_CONFIG_PATH`.
- Optional HSL linear solvers (MA27/MA57) need a separate licence.

Continuous integration (`.github/workflows/tests.yml`) runs:
- the full suite on Linux (Python 3.10–3.13, IPOPT from apt), macOS (IPOPT from Homebrew) and Windows (COIN-OR IPOPT binaries); a missing backend makes these jobs fail;
- pip-only jobs on macOS and Windows (TRUST_CONSTR; IPOPT tests skipped);
- a build and `twine check` of the distributions.

`docs.yml` builds the Sphinx documentation on every push and pull request, with warnings as errors, and deploys it to GitHub Pages from `main`.

`publish.yml` uploads gemseo-nlp to PyPI when a GitHub release is published. It uses PyPI trusted publishing, which must first be configured on pypi.org. It publishes gemseo-nlp itself, not IPOPT.

The algorithms are registered through the `gemseo_plugins` entry point:

```python
from gemseo import execute_algo

execute_algo(problem, algo_name="IPOPT_LM", max_iter=1000, mu_strategy="adaptive")
execute_algo(problem, algo_name="TRUST_CONSTR", max_iter=1000)
```

`mu_strategy="adaptive"` cut IPOPT's evaluations by about 35% in the benchmark (E6). The default is IPOPT's own (`monotone`), which is what the benchmark used.

## Main benchmark results (details in `docs/REPORT.md`)

- **Small problems** (14 Hock–Schittkowski problems + Power2, 10 starting points each): same success rate as SLSQP (93%). Cost relative to SLSQP: IPOPT_LM 1.09×. Augmented_Lagrangian_order_1 costs 8.8×.
- **Scaling** (sparse problems up to n = 3000, m = 900):
  - IPOPT_LM solves 100% of instances in 1–4 s, with 15 ms of solver overhead per evaluation at n = 1000.
  - SLSQP times out at n = 1000 and runs out of memory (over 11 GB) at n = 3000 with m ≈ n.
- **Declaring linear constraints:** the same number of iterations, but 0.3–0.6× the wall time.
- **Bound-only problems:** L-BFGS-B remains the best choice; the interior-point methods cost about 3× more. Set `ftol_rel=ftol_abs=xtol_rel=xtol_abs=0` (and e.g. `gtol=1e-8`): with GEMSEO's defaults, L-BFGS-B reaches a KKT point in only 0–20% of runs; without them, in 100%, at 3% extra cost.

**Benchmark limitations:**
- IPOPT was the Debian 3.11.9 build (MUMPS, reference BLAS); conda-forge IPOPT 3.14 was not available in the benchmark environment.
- pyoptsparse, ParOpt, SNOPT and CUTEst were not run.

## Repository layout

| Path | Content |
|---|---|
| `src/gemseo_nlp/` | Plugin: `ipopt.py`, `uno.py`, `trust_constr.py`, `_stacked_nlp.py`, `settings/` |
| `tests/` | Unit tests on problems with known optima (100 tests) |
| `benchmarks/nlpbench/` | Problem library (Hock–Schittkowski, Power2, scalable families), harness, experiments E1–E6, analysis, gemseo-benchmark data profiles |
| `benchmarks/results/` | Raw results (JSON lines), generated tables (`report/RESULTS.md`) and figures |
| `benchmarks/probes/` | Small scripts used to check solver behaviour |
| `docs/` | Spike report and solver review |

To rerun the benchmarks:

```bash
cd benchmarks
python -m nlpbench.experiments E1 E2 E3 E4 E5 E6   # writes results/<E>.jsonl (resumable)
python -m nlpbench.gb_profiles                      # gemseo-benchmark data profiles
python -m nlpbench.analyze                          # results/report/
```

## Status

Prototype (0.1.0.dev0), written against GEMSEO 6.3.3 and cyipopt 1.8 / IPOPT 3.11.9 and 3.14.20. A possible upstream path: contribute the sparse and linear-constraint handling to `gemseo-ipopt`.

## License

LGPL-3.0-or-later, like GEMSEO. The dependencies are separate packages: IPOPT and cyipopt (EPL-2.0), MUMPS (CeCILL-C).
