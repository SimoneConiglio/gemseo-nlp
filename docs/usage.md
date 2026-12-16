# Usage

The algorithms are ordinary GEMSEO optimization algorithms. Use them wherever GEMSEO
takes an algorithm name or a settings model: {func}`gemseo.execute_algo`, a scenario's
`execute`, or a sub-algorithm setting. The examples below are complete scripts in
`docs/examples/`.

## On an optimization problem

`docs/examples/quickstart.py` solves Hock–Schittkowski 71 with an added linear
constraint. The problem has bounds, a nonlinear inequality, a nonlinear equality and
a linear inequality.

```{literalinclude} examples/quickstart.py
:language: python
:start-at: def create_problem
:end-before: if __name__
```

Choose the algorithm by name, with keyword settings, or with a validated settings model:

```{literalinclude} examples/quickstart.py
:language: python
:start-at: from gemseo_nlp.settings import
```

Both runs reach f = 17.0140, the known optimum of HS071.

## In an MDO scenario

`docs/examples/scenario.py` uses the Sellar problem with the MDF formulation:

```{literalinclude} examples/scenario.py
:language: python
:start-at: disciplines =
```

Both algorithms reach the Sellar optimum, 3.18339.

## Constraint conventions

GEMSEO's conventions are used unchanged:

- inequality constraints are `g(x) ≤ 0`;
- equality constraints are `h(x) = 0`;
- bounds come from the design space.

Unlike SLSQP or COBYLA, the algorithms do not need positive constraints, so GEMSEO
does not flip any sign.

## Declaring linear constraints

Give linear constraints as {class}`~gemseo.core.mdo_functions.mdo_linear_function.MDOLinearFunction`
(coefficient matrix `A` and value at zero `b`, so that the function is `A x + b`):

```python
from gemseo.core.mdo_functions.mdo_linear_function import MDOLinearFunction

problem.add_constraint(
    MDOLinearFunction(A, "budget", value_at_zero=b), constraint_type="ineq"
)
```

gemseo-nlp then does the following:

- reads the constant Jacobian once at the starting point and never evaluates it again;
- keeps its exact sparsity pattern;
- with `IPOPT_LM`, sets IPOPT's `jac_c_constant` or `jac_d_constant` when every
  equality or every inequality constraint is linear;
- with `TRUST_CONSTR`, passes the rows as a {class}`scipy.optimize.LinearConstraint`.

In the benchmark this halved wall time but did not change the number of iterations
(see {doc}`benchmarks`). Set `declare_linear_constraints=False` (IPOPT_LM,
TRUST_CONSTR) to treat them as generic functions instead.

## Sparse Jacobians

For large problems, return constraint Jacobians as SciPy sparse matrices or arrays
({class}`scipy.sparse.csr_array`, ...). gemseo-nlp keeps them sparse all the way to the
solver. Without this, GEMSEO converts them to dense arrays, which made IPOPT about 90×
slower at n = 3000. `docs/examples/sparse.py` solves a problem with 2000 variables and
1000 nonlinear equality constraints in well under a second:

```{literalinclude} examples/sparse.py
:language: python
:pyobject: constraints_jacobian
```

```text
IPOPT_LM: f = 645.193147, feasible = True, 9 iterations, 0.15 s
UNO_IPM: f = 645.193147, feasible = True, 9 iterations, 0.04 s
```

The sparsity pattern found at the starting point is assumed to stay fixed. Positions
that are structurally non-zero but happen to be zero at the starting point must be
stored explicitly, as explicit zeros in the sparse matrix. If a later Jacobian has a
non-zero outside the pattern, the run stops with a {class}`ValueError` rather than
silently losing it.

Dense NumPy Jacobians remain supported: their pattern is treated as dense.

## Choosing an algorithm

```{list-table}
:header-rows: 1
:widths: 40 60

* - Situation
  - Recommendation
* - Bounds only
  - Keep L-BFGS-B, with `ftol_rel=ftol_abs=xtol_rel=xtol_abs=0` and e.g. `gtol=1e-8`
    (see below). Interior-point methods cost about 3× more on bound-only problems.
* - General constraints, up to a few hundred variables
  - `UNO_FILTERSQP` (as cheap as SLSQP in evaluations), or SLSQP.
* - General constraints, hundreds to thousands of variables or constraints
  - `IPOPT_LM` or `UNO_IPM`, with sparse Jacobians.
* - No IPOPT available
  - `UNO_IPM`, which installs from PyPI wheels.
```

## Stopping criteria and tolerances

These solvers stop on their own KKT test, which checks primal feasibility,
stationarity and complementarity:

| Algorithm | Main tolerances |
|---|---|
| IPOPT_LM | `tol`, `acceptable_tol`, `constr_viol_tol` |
| UNO_\* | `primal_tolerance`, `dual_tolerance` |
| TRUST_CONSTR | `gtol`, `xtol`, `barrier_tol` |

GEMSEO's own criteria on successive iterates (`ftol_rel`, `ftol_abs`, `xtol_rel`,
`xtol_abs`) are **0, that is off, by default**. GEMSEO's SciPy algorithms (L-BFGS-B,
SLSQP, TNC) set them to 1e-9 instead. With 1e-9 they stopped L-BFGS-B short of a KKT
point in 80–100% of the benchmark runs. Setting them to a positive value enables them
here too.

`max_iter` is still GEMSEO's budget of iterations (new design points). The solvers'
own iteration limits (`max_solver_iter`) are set high so that GEMSEO's budget applies.

`eq_tolerance`, the tolerance GEMSEO uses to judge whether a result is feasible,
defaults to 1e-6, as for SciPy's algorithms. GEMSEO's generic default is 1e-2.

## Recommended IPOPT settings

`mu_strategy="adaptive"` reduced IPOPT_LM's evaluations by about 35% on the sparse
benchmark family. `limited_memory_max_history=20` helps slightly on harder problems.
The defaults are IPOPT's own values (`monotone`, 6). Any other IPOPT option can be passed
through `ipopt_options`; any Uno option through `uno_options`:

```python
execute_algo(problem, algo_name="IPOPT_LM", max_iter=1000,
             mu_strategy="adaptive", ipopt_options={"nlp_scaling_method": "none"})
execute_algo(problem, algo_name="UNO_IPM", max_iter=1000,
             uno_options={"linear_solver": "MUMPS"})
```
