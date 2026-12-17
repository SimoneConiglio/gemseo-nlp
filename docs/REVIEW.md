# Step 1: Review of gradient-based local NLP solvers for GEMSEO

> **Update 2026-12-17.** Uno already has a GEMSEO plugin, `unopy.gemseo` (algorithms `UNO_Filter_SQP`, `UNO_Filter_SLP`, `UNO_Funnel_SQP`, `UNO_IPOPT`). It was added by François Gallard to Uno's main branch on 2026-11-18 (Uno PR #705) and is not yet in a PyPI release of unopy, which is why this document missed it. gemseo-nlp has since dropped its own Uno wrapper and focuses on IPOPT. The Uno measurements below come from that exploratory wrapper (branch `spike-2026-12`).

> Step 1 deliverable, written before steps 2–3. Findings from the wrapping and benchmarking (sparse Jacobians densified by GEMSEO, the 1e-2 default equality tolerance, measured performance) are in `REPORT.md`.

Date: 2026-12-16. Environment: Python 3.12 venv, GEMSEO 6.3.3, scipy 1.15.2, numpy 2.3.3, pydantic 2.11.9.

**Legend.** **[V]** means I verified it in this container by installing, running or reading the installed code. **[D]** comes from documentation or my own knowledge and has not been checked here yet.

## 1. Scope criteria

A solver is in scope only if it meets all four of these:

- **(a)** It handles bounds, nonlinear inequality constraints and nonlinear equality constraints.
- **(b)** It exploits constraints declared linear.
- **(c)** It uses analytic or adjoint gradients.
- **(d)** It scales to roughly 10^3 variables and constraints, through a limited-memory Hessian or sparse linear algebra.

## 2. What GEMSEO 6.3.3 offers today [V]

Gradient-based local algorithms registered in GEMSEO 6.3.3, from `list_algos.py`:

| GEMSEO name | Backend | Bounds | Ineq | Eq | Linear constraints exploited? | Hessian / scaling |
|---|---|---|---|---|---|---|
| SLSQP | scipy (Kraft) | yes | yes | yes | **no** (all constraints go to scipy as generic callables) | dense BFGS, dense LSQ subproblem, O(n²) memory and O(n³) time |
| L-BFGS-B | scipy | yes | no | no | n/a | limited memory, scales (the reference) |
| TNC | scipy | yes | no | no | n/a | truncated Newton, scales |
| NLOPT_SLSQP | NLopt 2.9 | yes | yes | yes | **no** | same dense SLSQP algorithm as scipy |
| NLOPT_MMA | NLopt | yes | yes | **no** | no | separable convex approximations, scales in n, inequality only |
| NLOPT_BFGS | NLopt | yes | no | no | n/a | low-storage BFGS |
| Augmented_Lagrangian_order_1 | GEMSEO (pure Python) | via sub-solver | yes | yes | indirectly: `sub_problem_constraints` keeps named constraints in the sub-problem | scales when the sub-solver is L-BFGS-B, but convergence is first-order on the multipliers (outer loop) |
| Augmented_Lagrangian_order_0 | GEMSEO | via sub-solver | yes | yes | same | gradient-free multiplier update |

Linear programming solvers (`DUAL_SIMPLEX`, `INTERIOR_POINT`, `Scipy_MILP`) are the only places where GEMSEO uses `problem.is_linear`. **No GEMSEO built-in NLP solver passes `MDOLinearFunction` constraints to the solver as linear.** [V] (grep of `algos/opt/scipy_local`, `nlopt` and `augmented_lagrangian`)

scipy's `trust-constr` is not wrapped in GEMSEO. [V] It accepts `LinearConstraint` objects and sparse Jacobians, but its quasi-Newton options (BFGS and SR1 `HessianUpdateStrategy`) store a dense n×n matrix, so it is not limited-memory. [D]

**Conclusion.** GEMSEO core has no solver that meets (a) to (d). The only scalable option that handles equality constraints is the Augmented Lagrangian with an L-BFGS-B sub-solver, and it is not a Newton-type method on the KKT system.

## 3. GEMSEO plugins on PyPI

| Plugin | Version | Solvers | Status on GEMSEO 6.3.3 |
|---|---|---|---|
| gemseo-ipopt | 1.0.0 (2025-10) | IPOPT through `cyipopt.minimize_ipopt` | **Broken [V]**: `_run` reads `self._normalize_ds`, which no longer exists (it is now `self._settings.normalize_design_space`), so it raises `AttributeError` at the first call. Design limits [V]: (1) it uses cyipopt's scipy-style interface, so every constraint Jacobian is passed **dense**; (2) linear constraints are **not** flagged (`jac_c_constant`/`jac_d_constant` exist as settings, but they are global, all-or-nothing switches); (3) it does not declare `require_gradient=True`; (4) it forces `tol=1e-20` and leaves stopping to GEMSEO's criteria. With no Hessian supplied, cyipopt switches to `hessian_approximation=limited-memory` [V]. |
| gemseo-pyoptsparse | 1.1.1 (2026-01) | pyoptsparse **SLSQP and SNOPT only** | Not installable here, because pyoptsparse is not on PyPI (conda-forge only) and a source build was not allowed in this session. Source read [V]: it **does** pass `MDOLinearFunction` constraints as `linear=True` with their constant Jacobian, which is the only GEMSEO wrapper that does. The design is a single block variable `x` with dense Jacobians. IPOPT and ParOpt through pyoptsparse are **not** exposed. SNOPT needs a licensed source. |
| gemseo-mma | 4.0.0 (2025-10) | Svanberg MMA/GCMMA | Installs [V]. Inequality only. Crashes on a problem without constraints (`need at least one array to concatenate`) [V]. |
| gemseo-pymoo, gemseo-pdfo, gemseo-pseven, gemseo-scilab | | evolutionary, derivative-free, commercial | Out of scope (not gradient-based local NLP, or proprietary). |

There is no Uno, ParOpt, KNITRO or WORHP plugin on PyPI. [V] (PyPI JSON API; names checked: gemseo-ipopt, gemseo-pyoptsparse, gemseo-mma, gemseo-nlopt, gemseo-cma, gemseo-ipopt-plugin)

## 4. Open-source and commercial NLP solvers outside GEMSEO

| Solver | Class | Constraints | Linear constraints | Hessian | Sparsity | License | Python install | Notes |
|---|---|---|---|---|---|---|---|---|
| **IPOPT** 3.14 (via cyipopt 1.8) | primal-dual interior point, filter line search | bounds, eq, ineq (`g_L ≤ g(x) ≤ g_U`) | only global flags `jac_c_constant` and `jac_d_constant` (all equality or all inequality constraints) [D]; no per-constraint flag | exact, or `limited-memory` (L-BFGS on the Lagrangian) [V] | sparse KKT (MUMPS; HSL MA27/57/97 if available) | EPL-2.0 | **PyPI is sdist only [V]**; wheels exist only on conda-forge. Here it was built against Debian `coinor-libipopt-dev` **3.11.9** (old, MUMPS) [V] | mature (20+ years) and very widely used. The cyipopt low-level `Problem` class gives sparse Jacobian structure. |
| **Uno** 2.x (via `unopy` 0.4.17) | unified framework: SQP, SLP or interior point, with filter, funnel or merit globalisation; presets `ipopt`, `filtersqp`, `funnelsqp`, `filterslp` | bounds, eq, ineq | problem-level type only (`PROBLEM_LINEAR`/`NONLINEAR`); **no per-constraint linear flag** in the Python API [V] | exact, `LBFGS` (`quasi_newton_memory_size`), `identity`, `zero` [V] | sparse COO Jacobian, sparse KKT (MUMPS); QP/LP via HiGHS in the wheel; BQPD, MA27 and MA57 only in custom builds [V/D] | MIT | **pip wheels for manylinux, macOS and Windows, CPython 3.10–3.14 [V]** | young (2024–2026, one main developer, Cyril Vanaret), very active. **Solves HS071 with gradients and L-BFGS only, under all four presets [V]** (6–11 objective evaluations). |
| scipy trust-constr | Byrd–Omojokun SQP trust region (equality) and barrier trust region | bounds, eq, ineq | **yes**, through `LinearConstraint` [D] | exact or dense BFGS/SR1 | sparse Jacobians accepted | BSD | ships with scipy | not wrapped in GEMSEO; dense quasi-Newton limits n to a few thousand. |
| NLopt SLSQP / MMA / CCSAQ / AUGLAG | SQP (dense), MMA (inequality only), augmented Lagrangian (sub-solver of your choice) | SLSQP and AUGLAG: eq + ineq; MMA and CCSAQ: inequality only | no | dense (SLSQP); none (MMA) | no | MIT/LGPL | PyPI wheels [V] | AUGLAG + LBFGS sub-solver is the same idea as GEMSEO's Augmented Lagrangian. |
| pyoptsparse (MDO Lab) | framework: SLSQP, IPOPT, ParOpt, SNOPT, NLPQLP, CONMIN, ... | all | **yes, `linear=True` per constraint group, sparse Jacobians** [D, consistent with the gemseo-pyoptsparse source] | depends on the optimizer | sparse (COO/CSR per block) | LGPL-3 | conda-forge only (meson + Fortran build), **not on PyPI** [V] | strong design for linear constraints and sparsity; heavy install. |
| ParOpt (Kennedy) | interior point with trust region; L-BFGS/L-SR1; MMA | all | dense linear constraints supported [D] | limited memory | parallel (MPI) dense or sparse constraints | LGPL-3 [D] | source build only (Cython + MPI) | aimed at topology optimisation (many variables, few constraints). |
| SNOPT | sparse SQP, limited-memory quasi-Newton, explicit linear constraints | all | **yes** | limited memory | sparse | commercial | via pyoptsparse | the reference for criteria (a) to (d); comparison only. |
| KNITRO 16 | interior point (direct or CG) and active set / SQP | all | **yes** (`add_con_linear_struct`) [D] | exact, BFGS or **L-BFGS** | sparse | commercial | **PyPI wheel exists [V]** (needs a license) | comparison only. |
| WORHP | SQP + interior-point QP, sparse | all | yes [D] | sparse BFGS variants | sparse | commercial (free academic license) | no PyPI package [V] | comparison only. |

## 5. Gap analysis

1. **No working wrapper in GEMSEO 6.3 meets all of (a) to (d).**
   - gemseo-ipopt would come close, but it is broken on 6.3.3, passes dense Jacobians, and ignores linearity.
   - gemseo-pyoptsparse exploits linearity but offers only dense SLSQP and licensed SNOPT, and cannot be installed with pip.
2. **Linear constraints are thrown away** by every built-in solver. Only gemseo-pyoptsparse uses `MDOLinearFunction.coefficients`.
3. **Install friction is the main obstacle for IPOPT.** PyPI has only the cyipopt sdist, so users need conda-forge or a system libipopt; Debian/Ubuntu ship 3.11.9, from 2014.
4. **Uno is the easiest to deploy** (MIT, pip wheels on every platform) and already has an L-BFGS Hessian, SQP and interior-point modes, and sparse Jacobians. Its gaps:
   - it is young (API at 0.x);
   - its Python API has no per-constraint linear flag;
   - its QP solver in the pip wheel is HiGHS, which handles only convex QPs. That is fine with an L-BFGS Hessian, which is positive definite, but rules out the exact-Hessian SQP mode.
5. **No sparsity path in GEMSEO-to-solver plumbing.** GEMSEO functions return dense or sparse Jacobians (`sparse` arrays are supported in MDOFunction), but no wrapper forwards the sparsity structure.

## 6. Proposed next steps (2 and 3, not started)

1. **Plugin `gemseo-nlp` (working name).** Each solver gets a `BaseOptimizationLibrary` subclass, a Pydantic settings model and an entry point.
   - **`IPOPT_LM`**: cyipopt **low-level** `cyipopt.Problem`, not `minimize_ipopt`.
     - Stack all constraints into a single `g(x)` with `cl`/`cu`, ordered linear first and then nonlinear.
     - Give the Jacobian sparsity structure.
     - Cache the linear rows (constant Jacobian), and set `jac_c_constant`/`jac_d_constant` when every equality or inequality constraint is linear.
     - Use `hessian_approximation=limited-memory`.
   - **`UNO_FILTERSQP_LBFGS`, `UNO_IPM_LBFGS`, `UNO_FUNNELSQP_LBFGS`** via `unopy`, with sparse COO Jacobians.
     - Linear rows are evaluated once and reused.
     - The Uno API has no way to declare them linear, so I will measure the cost of that.
   - Optional: **`TRUST_CONSTR`** (scipy), since it is cheap to add and is the only pip-only solver that takes per-constraint linear declarations.
   - Unit tests: HS071, HS035 (with linear constraints), HS006 and HS040 (equality), and checks that linear and nonlinear declarations reach the same optimum.
2. **Benchmark** with gemseo-benchmark.
   - PyPI's latest is **5.0.0**, not 4.x; I would use 5.0.0 unless you want 4.x.
   - Problems: HS (a subset coded by hand), GEMSEO problems (Power2, Rosenbrock, ...), and scalable families with independent n and m (for example a chained Rosenbrock with chained equality and inequality constraints, plus random linear constraints).
   - CUTEst through pycutest needs a Fortran toolchain and the SIF decoder built from source. GitHub source builds were blocked in this session, so it is likely **not feasible here**.
   - References: SLSQP, NLOPT_SLSQP, Augmented_Lagrangian_order_1 + L-BFGS-B, and L-BFGS-B on bound-only problems.

## 7. What could not be installed or run (so far)

| Item | Result |
|---|---|
| cyipopt | Built only against **IPOPT 3.11.9** from apt (`coinor-libipopt-dev`). micromamba/conda-forge, which would give IPOPT 3.14, was blocked by the session's permission policy. |
| pyoptsparse, and so gemseo-pyoptsparse, IPOPT/ParOpt via pyoptsparse, and SNOPT | Not installed. Not on PyPI, and the GitHub source build was blocked. |
| ParOpt | Not attempted (source and MPI build only). |
| KNITRO, WORHP, SNOPT | Commercial; no license, not run. |
| gemseo-ipopt 1.0.0 | Installed, but fails on GEMSEO 6.3.3 (`AttributeError: _normalize_ds`). |
