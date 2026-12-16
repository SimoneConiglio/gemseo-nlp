# How the wrappers work

This page explains what gemseo-nlp does between GEMSEO and the solvers. It is useful
for understanding the results, and for anyone extending the plugin.

## Plugin structure

Each solver backend is a subclass of GEMSEO's
{class}`~gemseo.algos.opt.base_optimization_library.BaseOptimizationLibrary`:

| Class | Module | Algorithms |
|---|---|---|
| {class}`~gemseo_nlp.ipopt.CyIpoptLibrary` | `gemseo_nlp.ipopt` | `IPOPT_LM` |
| {class}`~gemseo_nlp.uno.UnoLibrary` | `gemseo_nlp.uno` | `UNO_IPM`, `UNO_FILTERSQP`, `UNO_FUNNELSQP` |
| {class}`~gemseo_nlp.trust_constr.TrustConstrLibrary` | `gemseo_nlp.trust_constr` | `TRUST_CONSTR` |

Each algorithm has a Pydantic settings model in {mod}`gemseo_nlp.settings`. They all
derive from {class}`~gemseo_nlp.settings._base.BaseNLPSettings`. The package is
registered in `pyproject.toml` under the `gemseo_plugins` entry point, which GEMSEO's
factories scan.

## One stacked constraint block

IPOPT and Uno expect a single constraint vector `c_L ≤ c(x) ≤ c_U` with one sparse
Jacobian. {class}`~gemseo_nlp._stacked_nlp.StackedNLP` builds it from GEMSEO's
preprocessed constraints, which are already normalized and backed by GEMSEO's database:

1. **Linear constraints come first.** These are the constraints whose original function
   is an {class}`~gemseo.core.mdo_functions.mdo_linear_function.MDOLinearFunction`.
   Their Jacobian is read once at the starting point (GEMSEO's database already holds it),
   explicit zeros are removed, and the values are stored. They are never evaluated again.
2. **Nonlinear constraints come next.** A dense Jacobian gives a dense pattern. A SciPy
   sparse Jacobian at the starting point gives that matrix's pattern, which is then
   assumed constant. Every later Jacobian is checked against it, and a non-zero outside
   the pattern raises an error.
3. **Bounds on the constraints:** equality rows get `c_L = c_U = 0`; inequality rows get
   `c_L = -∞`, `c_U = 0`. This is GEMSEO's `g(x) ≤ 0` convention, so no sign flip is
   needed.

Values are still obtained through GEMSEO's functions, so the database, the evaluation
counters, the iteration callbacks and the stopping criteria keep working. Linear
constraint values are cheap to compute, and are evaluated so that the database stays
complete.

## Keeping Jacobians sparse

By default, GEMSEO converts every Jacobian to a dense array before handing it to an
algorithm (`EvaluationProblem._convert_array_to_dense`). Only libraries that declare
`_SUPPORT_SPARSE_JACOBIAN = True` receive sparse matrices; in GEMSEO 6.3 these are
the LP and MILP libraries. All gemseo-nlp libraries set it.

In the benchmark, this one flag reduced IPOPT_LM's time per evaluation at n = 3000 from
5.5 s to 0.06 s.

## Bounds

GEMSEO refuses to evaluate a design point outside the design space. Two safeguards
prevent that:

- Every callback projects `x` onto the bounds. This only matters for round-off.
- IPOPT's `bound_relax_factor` defaults to 0 instead of 1e-8. Otherwise IPOPT relaxes
  the bounds slightly and returns points just outside them.

## Termination

**Stop signals from GEMSEO.** GEMSEO stops a driver by raising a `TerminationCriterion`
(`max_iter`, `max_time`, `ftol`, `xtol`, `kkt`, ...) from inside a function evaluation,
which here means from inside a solver callback.

- **cyipopt** propagates the exception after aborting IPOPT.
- **Uno** catches exceptions raised in callbacks and treats them as evaluation errors.
  gemseo-nlp therefore records the exception in a
  {class}`~gemseo_nlp._stacked_nlp.TerminationGuard`, stops Uno through its termination
  callback, and re-raises the exception afterwards. GEMSEO then reports the stop as it
  does for any other algorithm.

**Default criteria.** GEMSEO's f/x criteria on successive iterates are off by default
(`ftol_*` and `xtol_*` set to 0, as in GEMSEO's generic settings; its SciPy algorithms
use 1e-9), so the solvers' KKT tests decide convergence. `eq_tolerance` defaults to
1e-6, overriding GEMSEO's generic 1e-2.

## Windows DLLs

When cyipopt is built against the COIN-OR binaries, the IPOPT DLLs stay in
`%IPOPTWINDIR%\bin`. Since Python 3.8, Windows does not search `PATH` for an extension
module's dependencies. {func}`~gemseo_nlp.ipopt.import_cyipopt` therefore registers
that folder with {func}`os.add_dll_directory` before importing cyipopt.

## Known limitations

- IPOPT has no per-constraint linear flag (only `jac_c_constant` and `jac_d_constant`),
  and Uno's Python API has none at all. Declaring linearity saves Jacobian
  evaluations, but neither solver keeps linear constraints satisfied at every iterate.
  SNOPT does, and that matters when a simulation cannot be evaluated outside the region
  the linear constraints define.
- No exact Hessians are used: GEMSEO functions provide first derivatives only.
- Uno's SQP presets in the PyPI build use HiGHS for their QP subproblems and do not
  scale in time beyond a few hundred variables.
- The sparsity pattern of nonlinear constraint Jacobians is taken at the starting point.
