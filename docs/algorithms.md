# Algorithms

Both algorithms handle bounds, equality constraints and inequality constraints. Both
require gradients: the objective's and the constraints' Jacobians, analytic or by
adjoint.

Each table lists the settings an algorithm adds, plus the GEMSEO settings whose default
gemseo-nlp changes. GEMSEO's common settings, such as `max_iter`, `max_time` and
`normalize_design_space`, are also accepted; see GEMSEO's documentation. The tables are
generated from the Pydantic settings models when the documentation is built.

## IPOPT_LM

IPOPT is a primal-dual interior-point method with a filter line search
([Wächter & Biegler, 2006](https://doi.org/10.1007/s10107-004-0559-y)). gemseo-nlp
calls it through cyipopt's low-level `cyipopt.Problem` interface:

- `hessian_approximation=limited-memory`: L-BFGS on the Lagrangian;
- the sparse KKT system is factorized by MUMPS, or by an HSL solver if available;
- the constraint Jacobian is passed in coordinate form;
- linear constraints are declared constant where IPOPT allows it.

- **Library:** `cyipopt` (EPL-2.0)
- **Settings model:** {class}`gemseo_nlp.settings.IPOPT_LM_Settings`

```{include} _generated/IPOPT_LM_Settings.md
```

## Uno

gemseo-nlp does not wrap [Uno](https://github.com/cvanaret/Uno). Uno ships its own
GEMSEO plugin, `unopy.gemseo`, with the algorithms `UNO_Filter_SQP`, `UNO_Filter_SLP`,
`UNO_Funnel_SQP` and `UNO_IPOPT`. It is on Uno's main branch and not yet in a PyPI
release of unopy (0.4.17 at the time of writing). Uno results in the
{doc}`benchmarks` come from an exploratory wrapper written during the spike, before
that plugin was known.

## TRUST_CONSTR

SciPy's [trust-constr](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-trustconstr.html)
method:

- **Algorithm:** a Byrd–Omojokun SQP for equality constraints, combined with a barrier
  trust region for inequalities.
- **Linear constraints** become a {class}`scipy.optimize.LinearConstraint`.
- **Nonlinear constraints** become one stacked {class}`scipy.optimize.NonlinearConstraint`
  with a sparse Jacobian.

Its quasi-Newton Hessian (BFGS or SR1) is a **dense** n×n matrix. That limits it to
small and medium problems. It was also the least accurate algorithm on the
Hock–Schittkowski set (71% success).

- **Library:** SciPy (BSD)
- **Settings model:** {class}`gemseo_nlp.settings.TRUST_CONSTR_Settings`

```{include} _generated/TRUST_CONSTR_Settings.md
```
