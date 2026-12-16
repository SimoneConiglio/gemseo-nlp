# gemseo-nlp

[![tests](https://github.com/SimoneConiglio/gemseo-nlp/actions/workflows/tests.yml/badge.svg)](https://github.com/SimoneConiglio/gemseo-nlp/actions/workflows/tests.yml)

Scalable gradient-based local NLP solvers for [GEMSEO](https://gemseo.org) 6.3: IPOPT and Uno with limited-memory Hessians and sparse constraint Jacobians. Linear constraints are detected and their Jacobians are evaluated only once.

GEMSEO 6.3 has no built-in local solver that both scales to hundreds or thousands of variables and constraints and handles nonlinear equality constraints:

- SLSQP is dense (O(n²) memory, O(n³) time);
- L-BFGS-B handles bounds only;
- MMA handles inequality constraints only;
- the Augmented Lagrangian is slow and fragile.

This plugin fills that gap. See [`docs/REPORT.md`](docs/REPORT.md) for the benchmark (2,133 runs) and [`docs/REVIEW.md`](docs/REVIEW.md) for the review of existing solvers.

## Algorithms

| GEMSEO name | Backend | Method | When to use |
|---|---|---|---|
| `IPOPT_LM` | IPOPT via `cyipopt` (low-level interface) | interior point, L-BFGS Hessian, sparse KKT | default for large problems with general constraints |
| `UNO_IPM` | Uno via `unopy` (`ipopt` preset) | interior point, L-BFGS Hessian | same role as IPOPT_LM, pip-installable |
| `UNO_FILTERSQP` | Uno via `unopy` (`filtersqp` preset) | trust-region filter SQP, L-BFGS Hessian | replaces SLSQP up to a few hundred variables |
| `UNO_FUNNELSQP` | Uno via `unopy` (`funnelsqp` preset) | funnel SQP, L-BFGS Hessian | alternative to UNO_FILTERSQP |
| `TRUST_CONSTR` | SciPy `trust-constr` | Byrd–Omojokun SQP / barrier trust region, dense BFGS | small/medium problems; linear constraints become `LinearConstraint` |

All algorithms handle bounds, equality and inequality constraints, and require gradients.

### What the wrappers do

- **One stacked constraint block** `c_L ≤ c(x) ≤ c_U`, following GEMSEO's `g(x) ≤ 0` convention, with a COO Jacobian structure.
- **Linear constraints:** constraints whose original function is an `MDOLinearFunction` go first. Their Jacobian is read once at the starting point and never evaluated again. IPOPT gets `jac_c_constant` / `jac_d_constant` when all equality or inequality constraints are linear.
- **Sparse Jacobians stay sparse.** Without `_SUPPORT_SPARSE_JACOBIAN = True`, GEMSEO converts them to dense arrays, which made IPOPT about 90× slower at n = 3000. Return SciPy sparse Jacobians from your functions to benefit; the sparsity pattern at the starting point is assumed to stay fixed, and the wrapper raises an error if it changes.
- **The solver's own KKT test decides when to stop.** GEMSEO's `ftol_*` / `xtol_*` criteria default to 0 here: with GEMSEO's defaults they stop gradient solvers early.
- **`eq_tolerance` defaults to 1e-6.** GEMSEO's generic default is 1e-2.
- **Bounds:** iterates are projected onto the bounds, and IPOPT's `bound_relax_factor` is 0, because GEMSEO rejects points outside the design space.
- **GEMSEO's stop signals** (`max_iter`, `max_time`, ...) raised inside solver callbacks are re-raised cleanly. Uno, which swallows callback exceptions, is stopped through its termination callback.

## Installation

Everything installs with pip; no conda is required.

```bash
pip install -e ".[uno,test]"     # Uno and SciPy algorithms: PyPI wheels for Linux, macOS and Windows
```

IPOPT_LM also needs `cyipopt`. PyPI has cyipopt only as source code, with no wheels and no IPOPT binaries, so pip compiles it against an IPOPT library already installed on the system:

```bash
sudo apt-get install coinor-libipopt-dev liblapack-dev libblas-dev pkg-config   # Debian/Ubuntu
pip install -e ".[ipopt]"        # builds cyipopt against the system IPOPT
```

Alternatively, `conda install -c conda-forge cyipopt` gives a prebuilt cyipopt with a newer IPOPT (3.14).

Continuous integration (`.github/workflows/tests.yml`) runs:
- the full test suite on Linux, Python 3.10–3.13, with IPOPT from apt and Uno from PyPI; a missing backend makes these jobs fail;
- the Uno and SciPy tests on macOS and Windows with pip only (IPOPT tests skipped);
- a build and `twine check` of the distributions.

`publish.yml` uploads to PyPI when a GitHub release is published. It uses PyPI trusted publishing, which must first be configured on pypi.org.

The algorithms are registered through the `gemseo_plugins` entry point:

```python
from gemseo import execute_algo

execute_algo(problem, algo_name="IPOPT_LM", max_iter=1000, mu_strategy="adaptive")
execute_algo(problem, algo_name="UNO_IPM", max_iter=1000)
```

`mu_strategy="adaptive"` cut IPOPT's evaluations by about 35% in the benchmark (E6). The default is IPOPT's own (`monotone`), which is what the benchmark used.

## Main benchmark results (details in `docs/REPORT.md`)

- **Small problems** (14 Hock–Schittkowski problems + Power2, 10 starting points each): same success rate as SLSQP (93%). Cost relative to SLSQP: UNO_FILTERSQP 1.00×, IPOPT_LM 1.09×, UNO_IPM 1.13×. Augmented_Lagrangian_order_1 costs 8.8×.
- **Scaling** (sparse problems up to n = 3000, m = 900):
  - IPOPT_LM and UNO_IPM solve 100% of instances in 1–4 s, with 15 ms of solver overhead per evaluation at n = 1000.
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

Prototype (0.1.0.dev0), written against GEMSEO 6.3.3, cyipopt 1.8 / IPOPT 3.11.9 and unopy 0.4.17 / Uno 2.9.3. Possible upstream paths: fix and extend `gemseo-ipopt`, and add Uno to the GEMSEO plugin family.

## License

LGPL-3.0-or-later, like GEMSEO. The dependencies are separate packages: IPOPT and cyipopt (EPL-2.0), Uno and unopy (MIT), MUMPS (CeCILL-C).
