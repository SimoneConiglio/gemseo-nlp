# Scalable gradient-based NLP solvers for GEMSEO: spike report

> **Update 2026-12-17.** Uno already has a GEMSEO plugin, `unopy.gemseo` (algorithms `UNO_Filter_SQP`, `UNO_Filter_SLP`, `UNO_Funnel_SQP`, `UNO_IPOPT`). It was added by François Gallard to Uno's main branch on 2026-11-18 (Uno PR #705) and is not yet in a PyPI release of unopy, which is why this document missed it. gemseo-nlp has since dropped its own Uno wrapper and focuses on IPOPT. The Uno measurements below come from that exploratory wrapper (branch `spike-2026-12`).

Date: 2026-12-16. Paths below are relative to the repository root.
- Step 1, the review, is in `docs/REVIEW.md`.
- The generated tables are in `benchmarks/results/report/RESULTS.md` and the figures in `benchmarks/results/report/`.

## 0. Answer in short

1. **GEMSEO 6.3.3 has no local NLP solver that is scalable and handles nonlinear equality constraints.**
   - SLSQP and NLOPT_SLSQP are fast on small problems, but they stop working at n ≈ 1000. Each evaluation took about 1.1 s at n=1000 (dense O(n³) work). At n=3000 they **ran out of memory: more than 11 GB with 3000 equality constraints**.
   - The only scalable option for equality constraints is `Augmented_Lagrangian_order_1` with an L-BFGS-B sub-solver. It is unreliable:
     - it costs **8.8× more than SLSQP** on the Hock–Schittkowski (HS) problems;
     - it fails on every SparseQC instance from n=30 upward;
     - it stops on GEMSEO's objective-change criterion without reaching a KKT point.
2. **IPOPT and Uno, wrapped properly, give what is missing.**
   - **IPOPT with a limited-memory Hessian (IPOPT_LM)** and **Uno's interior-point preset (UNO_IPM)** reach 100% success on the SparseQC family up to n=3000 with m=900. The cost in f+g evaluations grows slowly with n (from about 54 to about 160).
   - Their solver overhead is **15 ms per evaluation at n=1000 and 50–60 ms at n=3000** (SLSQP: 1.1 s, then out of memory).
   - On the small HS problems they reach the same success rate as SLSQP, at 1.09× (IPOPT_LM) and 1.13× (UNO_IPM) its cost.
   - Uno's SQP mode (UNO_FILTERSQP) is the cheapest in evaluations: it matches SLSQP on HS (cost ratio 1.00, p=0.51), with **0.5–0.6× IPOPT's cost on SparseQC**. But in the pip build its time per iteration grows quickly with n (0.29 s per evaluation at n=1000, killed at n=3000). So it is the best small-to-medium replacement for SLSQP, not the large-n solver.
3. **Scalability required fixes outside the solvers, in how GEMSEO passes Jacobians and judges convergence.** All three are in my plugin:
   - GEMSEO turns sparse Jacobians into dense arrays unless the library sets `_SUPPORT_SPARSE_JACOBIAN = True`. Before I set it, IPOPT took **5.5 s per evaluation at n=3000**; after, 0.06 s.
   - Constraints declared linear (`MDOLinearFunction`) must have their Jacobians computed once and reused.
   - GEMSEO's objective/design tolerance stopping criteria (`ftol_*`, `xtol_*`) must be turned off so the solver's own KKT test decides when to stop.
4. **The cause of the L-BFGS-B convergence issue you saw in gemseo-box-subdivision is GEMSEO's default stopping criteria, not L-BFGS-B itself.**
   - On bound-only Rosenbrock with GEMSEO defaults, L-BFGS-B stops at a KKT point in **20% of runs at n=10 and 0% at n=100 and n=1000**.
   - With `ftol_*` and `xtol_*` set to 0 and `gtol=1e-8`, it reaches **100%**, at a **cost ratio of 1.03** (paired Wilcoxon p=5e-6).
   - Recommendation for box-subdivision: keep L-BFGS-B as the bound-only sub-solver, but turn GEMSEO's f/x tolerance criteria off (or use `kkt_tol_*`).
5. **Recommendation:**
   - **Yes**, a small dedicated plugin is worth making: IPOPT_LM and UNO_IPM as the scalable solvers, UNO_FILTERSQP as the small/medium SQP, with linear and sparse handling as prototyped in this repository (`src/gemseo_nlp/`).
   - Preferably **upstream it** by repairing gemseo-ipopt and adding Uno, together with two small GEMSEO core changes (section 5).
   - It is not a replacement for L-BFGS-B on bound-only problems: interior-point methods cost about 3× more there (section 3, E5).

## 1. What was done

| Step | Deliverable |
|---|---|
| 1. Review | `docs/REVIEW.md`: GEMSEO built-ins, PyPI plugins and external solvers, with a comparison table and gaps |
| 2. Wrap | this repository (`src/gemseo_nlp/`): plugin with IPOPT_LM, UNO_FILTERSQP, UNO_FUNNELSQP, UNO_IPM and TRUST_CONSTR. **100 unit tests pass.** |
| 3. Benchmark | `benchmarks/nlpbench/`: problem library, harness, experiments E1–E6 (**2,133 runs**), plus a gemseo-benchmark data-profile run |
| 4. Conclusions | This file |

### Plugin design (`gemseo-nlp`, GEMSEO 6.3 conventions)

**Structure:**
- One `BaseOptimizationLibrary` subclass per backend, with a Pydantic settings model per algorithm.
- Registered through the `gemseo_plugins` entry point.
- `positive_constraints=False`: GEMSEO's `g(x) ≤ 0` convention maps directly to `c_L ≤ c(x) ≤ c_U`.

**`_stacked_nlp.StackedNLP`** turns all GEMSEO constraints into one block for the solver:
- **Linear first:** constraints whose original function is an `MDOLinearFunction` come first. Their Jacobian is read once at x₀, from GEMSEO's database, and never evaluated again; its exact sparsity is kept.
- **Nonlinear after:** their sparsity pattern is dense, or taken from a SciPy sparse Jacobian at x₀. The plugin checks that later Jacobians stay within that pattern and raises an error otherwise.
- **Sparse kept sparse:** `_SUPPORT_SPARSE_JACOBIAN = True` stops GEMSEO from densifying.
- **Bounds:** callbacks project x onto the bounds. IPOPT's `bound_relax_factor` defaults to 0, because GEMSEO rejects points outside the design space.

**Termination:**
- A GEMSEO `TerminationCriterion` (max_iter, time, ...) raised inside a callback is kept and re-raised after the solve.
- Uno swallows callback exceptions, treating them as evaluation errors, so the plugin also stops it through Uno's termination callback.
- GEMSEO's `ftol_*` and `xtol_*` default to 0; the solvers use their KKT tests.
- `eq_tolerance` defaults to 1e-6. GEMSEO's generic default is **1e-2**, which made feasibility judgements wrong in the first test run.

**Per solver:**
- **IPOPT_LM:** low-level `cyipopt.Problem` with `hessian_approximation=limited-memory`. It sets `jac_c_constant` / `jac_d_constant` when every equality or inequality constraint is linear. IPOPT has no per-constraint linear flag.
- **UNO_\*:** `unopy` with `hessian_model=LBFGS` and presets filtersqp, funnelsqp and ipopt. The Python API has no linear flag.
- **TRUST_CONSTR:** linear constraints become `scipy.optimize.LinearConstraint`; nonlinear ones a stacked `NonlinearConstraint` with a sparse Jacobian. Its Hessian approximation is dense BFGS.

**Unit tests (`tests/`):**
- 13 problems with known optima (HS006/007/014/021/028/035/040/043/048/065/071/076 and Power2) × 5 algorithms;
- linear versus generic declaration reaches the same optimum, and a constraint declared linear never has its Jacobian evaluated;
- the stacked structure and the linear flags;
- sparse and dense Jacobians give the same solution;
- `max_iter` is respected;
- bound-only problems.

### Benchmark methodology

**Counting:**
- Every run counts user-level objective values `f`, objective gradients `g`, nonlinear constraint values `c` and Jacobians `cj`. GEMSEO's cache is not counted.
- **cost = f + g**, a gradient costing about one evaluation (adjoint).
- Every run has the same cap on objective evaluations, and a hard wall-clock limit (300 s, 120 s in E1). The limit kills the process, because compiled solver code cannot be interrupted.

**Quality**, computed from all evaluated points with the problem's own numpy functions:
- best objective among points with violation ≤ 1e-6 (bounds included);
- that point's violation;
- a relative KKT residual, using sign-constrained multipliers on the active set and solved with `lsq_linear`.

**Success:**
- f_best − f_ref ≤ τ·max(1, |f_ref|), with f_ref = min(known optimum, best found on the instance) and τ ∈ {1e-6, 1e-4}.
- The chained family has several local minima, so there "success" partly measures which basin a solver lands in; the **KKT ≤ 1e-5** rate measures convergence.
- **Caveat on the KKT column:** SQP iterates approach from the infeasible side, so the best point with violation ≤ 1e-6 is sometimes an earlier iterate. Their KKT rate (SLSQP, UNO_FILTERSQP on SparseQC) is therefore pessimistic. The objective-error columns are the primary measure.

**Statistics:**
- paired Wilcoxon signed-rank test on cost, over instances both configurations solved;
- exact binomial (McNemar) test on discordant successes.

**Execution:**
- 3 runs in parallel on 4 cores, one BLAS thread each;
- wall times are comparable within this study, not absolute.

**Problems:**
- 14 HS problems coded by hand with their published optima, plus GEMSEO's Power2.
- The Lukšan–Vlček chained Rosenbrock objective with trig-exp equality constraints (m = n−2).
- **SparseQC(n, m_eq, m_ineq, m_lin):** feasible by construction; each constraint couples 5 variables; nonlinear equalities, convex inequalities and linear inequalities.
- Bound-only generalized Rosenbrock in [−2, 2]ⁿ.
- All derivatives were checked against finite differences.

## 2. Environment and what could not be done

| Item | Status | Effect on conclusions |
|---|---|---|
| IPOPT | **3.11.9** from Debian apt (MUMPS, reference BLAS); cyipopt 1.8.0 compiled against it. Getting conda-forge IPOPT 3.14 required downloading micromamba, which **the session's permission policy blocked**. | IPOPT_LM is tested on a 2014 release with a slow BLAS and no HSL solvers. 3.14 has a better L-BFGS initialisation, and with HSL MA27/57 and OpenBLAS it should be at least as fast. The comparison with Uno (whose wheel bundles its own MUMPS) is probably slightly pessimistic for IPOPT. |
| pyoptsparse, gemseo-pyoptsparse, ParOpt, SNOPT | **Not installed.** Not on PyPI; the GitHub source build was **blocked by the permission policy**; SNOPT needs a licence. | No measurement of pyoptsparse's linear-constraint handling or of ParOpt. Conclusions about them come from source reading and documentation (REVIEW.md). |
| CUTEst / pycutest | **Not attempted.** It needs SIF decoder and CUTEst source builds, the same kind that was blocked. | Scalable families were coded by hand instead (Lukšan–Vlček style, SparseQC). There is no CUTEst-wide statistic. |
| KNITRO, WORHP | Commercial, not run. | Reference only. |
| gemseo-ipopt 1.0.0 | Installed but **broken on GEMSEO 6.3.3** (`AttributeError: _normalize_ds`). Replaced by IPOPT_LM. | — |
| gemseo-benchmark | 5.0.0 (the latest; the brief said 4.x). Used for data profiles on the HS group (`benchmarks/results/gemseo_benchmark/data_profile_HS.png`). | The Augmented Lagrangian is excluded there: its sub-problem evaluations are not in the top-level database gemseo-benchmark reads. My harness counts them. |

## 3. Results

Full tables are in `benchmarks/results/report/RESULTS.md`; the main numbers follow.

### E1: 14 HS problems + Power2 × 10 starting points (150 instances)

| algo | success τ=1e-6 | KKT ≤ 1e-5 | median f+g | cost / SLSQP (paired) | Wilcoxon p |
|---|---|---|---|---|---|
| SLSQP | 93% | 95% | 19 | 1 | — |
| NLOPT_SLSQP | 93% | 95% | 20 | 1.12 | 1.5e-17 |
| UNO_FILTERSQP | 93% | 89% | 18 | **1.00** | 0.51 |
| UNO_FUNNELSQP | 93% | 88% | 19 | 1.07 | 0.002 |
| IPOPT_LM | 93% | **97%** | 24 | 1.09 | 1.6e-9 |
| UNO_IPM | 93% | **97%** | 24 | 1.13 | 2.7e-11 |
| TRUST_CONSTR | 71% (33 fewer than SLSQP, p=2e-10) | 53% | 26 | 1.42 | 3e-14 |
| AL1+L-BFGS-B | 93% | 63% | 219 | **8.80** | 6.5e-23 |

The 7% that no method solves are starts that lead to other local minima. All gradient methods other than TRUST_CONSTR are statistically equal in success. Figures: `benchmarks/results/report/E1_data_profile.png`, `E1_performance_profile.png` and `benchmarks/results/gemseo_benchmark/data_profile_HS.png`. gemseo-benchmark gives the same ranking: UNO_FILTERSQP first, then SLSQP and NLOPT_SLSQP, then IPOPT_LM and UNO_IPM, with TRUST_CONSTR last.

### E2: scaling in n (m proportional to n)

Figures: `benchmarks/results/report/E2_scaling_n_sqc.png` and `E2_scaling_n_chained.png`.

**SparseQC, m = 3n/10 (m_eq = m_ineq = m_lin = n/10), median over 3 instances (1 at n=3000):**

| n | SLSQP time | IPOPT_LM time / f+g | UNO_IPM time / f+g | UNO_FILTERSQP time / f+g | TRUST_CONSTR time / f+g | AL1+L-BFGS-B |
|---|---|---|---|---|---|---|
| 100 | 0.6 s | 0.28 s / 99 | 0.23 s / 102 | 0.24 s / 70 | 0.67 s / 156 | fails (budget) |
| 300 | 14.8 s | 0.35 s / 102 | 0.22 s / 104 | 0.50 s / 72 | 1.2 s / 142 | fails |
| 1000 | **timeout (300 s)** | 0.79 s / 142 | 0.60 s / 140 | 8.8 s / 67 | 8.2 s / 216 | fails |
| 3000 | **timeout** | **4.1 s / 159** | **3.0 s / 163** | 192 s / 76 | 243 s / 328 | fails |

IPOPT_LM, UNO_IPM, UNO_FILTERSQP and TRUST_CONSTR solve 100% of instances at every n.

**Chained Rosenbrock + trig-exp equalities (m = n−2):**
- IPOPT_LM, UNO_IPM and UNO_FILTERSQP reach a KKT point in 100% of runs at every n, using 30–50 f+g. At n=3000, IPOPT_LM takes 0.9 s and UNO_IPM 0.34 s.
- SLSQP takes 25 s at n=1000 and runs **out of memory (more than 11 GB, process killed)** at n=3000.
- AL1+L-BFGS-B never reaches a KKT point: it stops on GEMSEO's `ftol` with violation about 8e-7.
- The success-rate column varies between 33% and 100% for every method, because the problem has two local minima (f≈0 and f≈6.23).

### E3: scaling in m at n = 500 (SparseQC, m = 3 … 900)

Figure: `benchmarks/results/report/E3_scaling_m.png`.
- IPOPT_LM and UNO_IPM stay at 0.2–0.6 s up to m=300 and reach 3–4 s at m=900, using about 100–150 f+g.
- UNO_FILTERSQP uses the fewest evaluations (48–78) at 1–2 s.
- SLSQP takes 40–120 s and over 1,000 f+g, except at m=900 (178 f+g), where the constraints fix most of the variables.
- TRUST_CONSTR spikes to 34 s at m=300.
- AL1 fails from m=30 upward.

### E4: linear constraints declared linear vs generic (n=200, 30 paired instances per algorithm)

| algo | cost ratio linear/generic (Wilcoxon p) | wall-time ratio (p) | c+cj generic → linear |
|---|---|---|---|
| IPOPT_LM | 1.00 (0.31) | **0.44** (2e-9) | 142 → 72 |
| UNO_IPM | 1.00 (0.44) | **0.56** (2e-9) | 156 → 78 |
| UNO_FILTERSQP | 1.05 (0.03) | **0.55** (2e-7) | 73 → 30 |
| TRUST_CONSTR | 0.99 (0.31) | **0.32** (5e-7) | 182 → 70 |
| SLSQP (built-in) | 1.00 (0.37) | 1.00 (0.72) | 748 → 104 |

- **Success was 100% in every case.**
- **Declaring linearity does not change the number of iterations** for these solvers. That is expected: an SQP or interior-point step already linearises a linear constraint exactly.
- The gain comes from not re-evaluating constant Jacobians and from cheaper linear algebra. Here that is 2–3× faster in wall time; with expensive adjoint Jacobians, the saving is one Jacobian evaluation per linear constraint per iteration.
- GEMSEO's SLSQP gains nothing, because its dense step dominates the time.
- A solver that keeps linear constraints satisfied at every iterate (SNOPT, or an active-set method on linear constraints) would add something none of the tested open-source solvers give. It matters when a simulation cannot be evaluated outside the region the linear constraints define.

### E5: bound-only generalized Rosenbrock (n = 10, 100, 1000; 10 starts each)

| algo | success τ=1e-6 (n=10/100/1000) | KKT ≤ 1e-5 (n=10/100/1000) | cost / L-BFGS-B (paired, both solved) |
|---|---|---|---|
| L-BFGS-B (GEMSEO defaults) | 90 / 90 / 90% | **20 / 0 / 0%** | 1 |
| **L-BFGS-B (ftol=xtol=0, gtol=1e-8)** | 90 / 90 / 90% | **100 / 100 / 100%** | **1.03** (p=5e-6) |
| SLSQP | 90 / 100% / timeout | 30 / 20% / — | 1.16 |
| IPOPT_LM | 90 / 90 / **0%** (budget of 10,000 f) | 100 / 100 / 0% | **3.10** |
| UNO_IPM | 90 / 90 / 0% (budget) | 100 / 90 / 0% | 2.62 |
| UNO_FILTERSQP | 80 / 100% / timeout | 100 / 100% / — | 2.99 |
| TNC (GEMSEO defaults) | 0 / 0 / 0% | 0% | stops after 50–130 evaluations |

- The 10% failures are a second local minimum of Rosenbrock (f ≈ 3.93).
- **L-BFGS-B remains the reference for bound-only problems.** The limited-memory interior-point methods need 2.6–3.1× more evaluations and do not finish within budget at n=1000. A large part of that is IPOPT's line search, which uses about 3 objective values per gradient.
- GEMSEO's default f/x stopping criteria leave L-BFGS-B short of a KKT point almost every time, and break TNC.

### E6: settings sensitivity

| config | bound-only Rosenbrock n=100: success / median f+g | SparseQC n=300: median f+g |
|---|---|---|
| IPOPT_LM default (monotone μ, history 6) | 90% / 3373 | 104 |
| IPOPT_LM μ adaptive | 100% / 3034 | **68** |
| IPOPT_LM μ adaptive + history 20 | 100% / 2895 | 67 |
| UNO_IPM default / memory 20 | 90% / 2886 → 2712 | 108 → 93 |
| L-BFGS-B tight (reference) | 90% / 1232 | — |

- `mu_strategy=adaptive` cuts IPOPT's cost by about 35% on SparseQC and slightly on Rosenbrock, so it should be the plugin default.
- Even tuned, interior-point methods stay about 2.3× more expensive than L-BFGS-B on bound-only problems.

### Solver overhead per evaluation (SparseQC, m = 0.3n, 30 evaluations; `benchmarks/results/overhead.txt`)

| n | SLSQP | IPOPT_LM | UNO_IPM | UNO_FILTERSQP | TRUST_CONSTR | AL1+L-BFGS-B |
|---|---|---|---|---|---|---|
| 300 | 30 ms | 8 ms | 9 ms | 18 ms | 21 ms | 5 ms |
| 1000 | 1,133 ms | 15 ms | 13 ms | 287 ms | 69 ms | 9 ms |
| 3000 | timeout (1 evaluation in 144 s) | 60 ms | 52 ms | killed (no evaluation in 150 s) | — | — |

Before the plugin kept Jacobians sparse, IPOPT_LM took 5,471 ms per evaluation at n=3000 and UNO_IPM 2,581 ms.

## 4. Gaps in what GEMSEO offers today

1. **No scalable local NLP solver handles nonlinear equality constraints.**
   - SLSQP and NLOPT_SLSQP are dense: O(n²) memory and O(n³) time, out of memory at n=3000 with m≈n.
   - MMA and NLOPT_MMA handle inequalities only.
   - The Augmented Lagrangian is slow and fragile:
     - it costs 8.8× more than SLSQP on HS;
     - it fails on SparseQC from n=30;
     - it stops on `ftol` before reaching a KKT point;
     - it raises a `TypeError` when a sub-problem stops on a termination criterion (4 runs).
2. **Linear constraints are thrown away** by every built-in NLP solver; only gemseo-pyoptsparse uses them.
3. **Sparse Jacobians are made dense by default.** `EvaluationProblem._convert_array_to_dense` is applied unless the library sets `_SUPPORT_SPARSE_JACOBIAN` (`base_driver_library.py:120`); only the LP and MILP libraries set it. This alone made IPOPT about 90× slower at n=3000.
4. **Default stopping and feasibility settings work against gradient solvers:**
   - `ftol_rel=ftol_abs=xtol_rel=xtol_abs=1e-9` stop L-BFGS-B before a KKT point in 80–100% of runs, and TNC almost at once.
   - The generic `eq_tolerance` default is 1e-2 (`BaseDriverSettings`). Only the SciPy settings override it to 1e-6, so a plugin inheriting `BaseOptimizerSettings` silently accepts equality violations up to 1e-2.
5. **The IPOPT plugin is broken on 6.3.3**, and even when working it passes dense Jacobians and ignores linear constraints.
6. **gemseo-benchmark cannot see sub-problem evaluations** of nested algorithms such as the Augmented Lagrangian, so their data profiles are wrong.

## 5. Recommendation: is a dedicated NLP plugin worth it?

**Yes.** It would fill a gap that no GEMSEO solver fills (nonlinear equalities at hundreds to thousands of variables), for a moderate maintenance cost, if the scope stays small.

### Scope

| Algorithm | Role | Notes |
|---|---|---|
| **IPOPT_LM** (cyipopt) | default scalable solver for general constraints | Default `mu_strategy=adaptive`. Mature; EPL-2.0. |
| **UNO_IPM** (unopy) | pip-only alternative to IPOPT; equal results | MIT, wheels for all platforms, so the easiest install. The API is still 0.x. |
| **UNO_FILTERSQP** | replacement for SLSQP up to about n=500 | As good as SLSQP on small problems, 0.5× IPOPT's evaluations on SparseQC, but the pip build does not scale in time. |
| TRUST_CONSTR | optional | Only pip-installable solver with per-constraint linear declaration. Weaker (71% on HS) and dense BFGS; low priority. |

Shared infrastructure, already prototyped:
- the stacked sparse constraint block with constant rows for linear constraints;
- KKT-based termination with GEMSEO's f/x criteria off by default;
- `_SUPPORT_SPARSE_JACOBIAN`;
- `eq_tolerance=1e-6`;
- clean propagation of `TerminationCriterion`.

### Where it should live

- The best place is upstream in the GEMSEO organisation:
  - **repair and extend `gemseo-ipopt`** (low-level interface, sparsity, linear flags, a GEMSEO 6.3 fix);
  - **add a `gemseo-uno` plugin** (or one combined `gemseo-nlp`).
- Propose two small core changes:
  - (a) document or enable `_SUPPORT_SPARSE_JACOBIAN` for third-party libraries;
  - (b) a per-library way to disable the f/x tolerance criteria by default for solvers with their own KKT test, and an `eq_tolerance` default consistent with SciPy's.
- A separate plugin under your own name is also fine. this repository (`src/gemseo_nlp/`) is ready to become one, but it would duplicate gemseo-ipopt.

### Maintenance cost (estimate)

- About 600 lines of library code plus tests.
- The main ongoing costs:
  - following GEMSEO's private API (`_run`, settings, `_SUPPORT_SPARSE_JACOBIAN`; gemseo-ipopt broke on exactly this);
  - following unopy's 0.x API;
  - packaging IPOPT: cyipopt has **no PyPI wheels**, so users need conda-forge (`conda install cyipopt`) or a system libipopt.
- A CI matrix with conda for IPOPT and pip for Uno covers it.

### Licensing

| Package | License |
|---|---|
| GEMSEO and its plugins | LGPL-3.0 |
| IPOPT, cyipopt | EPL-2.0 |
| Uno, unopy | MIT |
| MUMPS | CeCILL-C |
| HSL solvers (optional, faster) | free academic licence only |

All are compatible with an LGPL plugin that imports them as separate dependencies. Do not bundle HSL.

### Next steps worth doing

1. Repeat E2, E3 and E5 with **IPOPT 3.14 from conda-forge** (with OpenBLAS, and HSL MA57 if a licence is available) and with **CUTEst via pycutest**. Both were blocked here.
2. Test **pyoptsparse** IPOPT, SNOPT and ParOpt for linear-feasible iterates.
3. In gemseo-box-subdivision, rerun the Ackley 5D comparison with `L-BFGS-B(ftol=xtol=0, gtol=1e-8)`. E5 suggests most of the gap to SLSQP comes from GEMSEO's stopping criteria.
