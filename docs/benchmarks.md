# Benchmarks

The full report, with methodology, statistics and limitations, is in {doc}`REPORT`. The
raw results and the scripts that produced them are in `benchmarks/` (see
{doc}`development`). This page summarizes them.

:::{note}
The UNO_\* rows come from an exploratory Uno wrapper written during the spike, before
Uno's own GEMSEO plugin (`unopy.gemseo`) was known. gemseo-nlp no longer ships that
wrapper; the branch `spike-2026-12` reproduces these runs. The numbers are kept as
measurements of Uno's algorithms with sparse Jacobians and an L-BFGS Hessian.
:::

## Setup

**Counting.** Every run counts the user-level objective evaluations, objective
gradients, constraint values and constraint Jacobians. GEMSEO's cache is not counted.
The cost is f + g: with an adjoint, a gradient costs about one evaluation.

**Quality**, measured at the best point whose constraint violation is ≤ 1e-6:
- the objective error;
- the violation;
- a KKT residual.

**Success** means an objective within τ·max(1, |f_ref|) of the best known value.

**Statistics:** paired Wilcoxon tests on cost and exact binomial tests on success.

**Limitations.** IPOPT was the Debian 3.11.9 build, with MUMPS and reference BLAS.
pyoptsparse, ParOpt, SNOPT and CUTEst were not run.

| Experiment | Problems | Question |
|---|---|---|
| E1 | 14 Hock–Schittkowski problems + GEMSEO Power2, 10 starting points | accuracy and cost on small problems |
| E2 | chained Rosenbrock with trig-exp equalities (m = n−2); SparseQC (m = 0.3 n), n = 10…3000 | scaling in n |
| E3 | SparseQC, n = 500, m = 3…900 | scaling in m |
| E4 | SparseQC, n = 200, with linear constraints declared linear or not | value of linear declaration |
| E5 | bound-only generalized Rosenbrock, n = 10, 100, 1000 | bound-only problems, comparison with L-BFGS-B |
| E6 | settings variants of IPOPT_LM and UNO_IPM | sensitivity to settings |

## Small problems (E1)

| Algorithm | Success (τ = 1e-6) | KKT ≤ 1e-5 | Median f + g | Cost relative to SLSQP |
|---|---|---|---|---|
| SLSQP | 93% | 95% | 19 | 1 |
| UNO_FILTERSQP | 93% | 89% | 18 | **1.00** (p = 0.51) |
| IPOPT_LM | 93% | **97%** | 24 | 1.09 |
| UNO_IPM | 93% | **97%** | 24 | 1.13 |
| TRUST_CONSTR | 71% | 53% | 26 | 1.42 |
| Augmented_Lagrangian_order_1 + L-BFGS-B | 93% | 63% | 219 | 8.80 |

![E1 data profile](_generated/figures/E1_data_profile.png)

The same comparison with [gemseo-benchmark](https://gitlab.com/gemseo/dev/gemseo-benchmark)
5.0, as targets reached versus evaluations:

![gemseo-benchmark data profile](_generated/figures/data_profile_HS.png)

## Scaling in the number of variables (E2)

SparseQC with m_eq = m_ineq = m_lin = n/10:
- IPOPT_LM solves every instance, taking 4.1 s at n = 3000 with about 160 f + g.
  The exploratory UNO_IPM wrapper did the same in 3.0 s.
- SLSQP times out at n = 1000.
- On the chained family with m = n − 2, SLSQP ran out of memory (over 11 GB) at
  n = 3000.

![E2 scaling, SparseQC](_generated/figures/E2_scaling_n_sqc.png)

![E2 scaling, chained Rosenbrock](_generated/figures/E2_scaling_n_chained.png)

## Scaling in the number of constraints (E3)

![E3 scaling in m](_generated/figures/E3_scaling_m.png)

## Declaring linear constraints (E4)

Declaring constraints linear changed neither iterations nor success, as expected:
an SQP or interior-point step already linearizes a linear constraint exactly. Wall time
dropped, because constant Jacobians are not re-evaluated:

| Algorithm | Cost ratio, linear / generic | Wall-time ratio |
|---|---|---|
| IPOPT_LM | 1.00 | **0.44** |
| UNO_IPM | 1.00 | **0.56** |
| UNO_FILTERSQP | 1.05 | **0.55** |
| TRUST_CONSTR | 0.99 | **0.32** |
| SLSQP (GEMSEO) | 1.00 | 1.00 |

## Bound-only problems (E5)

L-BFGS-B remains the best choice for problems with bounds only. The interior-point
methods needed 2.6–3.1× more evaluations, and at n = 1000 they did not finish within
the budget.

GEMSEO's default f/x stopping criteria leave L-BFGS-B short of a KKT point. With them,
it reaches one in 20% of runs at n = 10 and 0% at n = 100 and 1000. With the criteria
turned off (`ftol_*` and `xtol_*` set to 0, `gtol=1e-8`), it reaches 100%, for 3% more
evaluations.

![E5 scaling, bound-only](_generated/figures/E5_scaling_bound.png)

## Solver overhead

Time per evaluation spent inside the solver, on SparseQC with m = 0.3 n and cheap
functions:

| n | SLSQP | IPOPT_LM | UNO_IPM | UNO_FILTERSQP | TRUST_CONSTR |
|---|---|---|---|---|---|
| 300 | 30 ms | 8 ms | 9 ms | 18 ms | 21 ms |
| 1000 | 1133 ms | 15 ms | 13 ms | 287 ms | 69 ms |
| 3000 | timeout | 60 ms | 52 ms | killed | — |
