# Algorithms

All algorithms handle bounds, equality constraints and inequality constraints. All of
them require gradients: the objective's and the constraints' Jacobians, analytic or by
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

## UNO_IPM, UNO_FILTERSQP, UNO_FUNNELSQP

[Uno](https://github.com/cvanaret/Uno) is a modular NLP solver that combines a
constraint-relaxation strategy, a subproblem (interior point, SQP or SLP) and a
globalization strategy (filter, funnel, merit function, line search or trust region).
Its presets reproduce known solvers. gemseo-nlp uses Uno's `LBFGS` Hessian model and
passes the constraint Jacobian in sparse coordinate form.

| Algorithm | Uno preset | Method |
|---|---|---|
| `UNO_IPM` | `ipopt` | filter line-search interior point |
| `UNO_FILTERSQP` | `filtersqp` | trust-region filter SQP |
| `UNO_FUNNELSQP` | `funnelsqp` | funnel SQP |

In the PyPI build of Uno, the SQP presets solve their QP subproblems with HiGHS.
Their time per iteration grew fast with n in the benchmark: 0.29 s per evaluation at
n = 1000, against 0.013 s for UNO_IPM. Prefer UNO_IPM beyond a few hundred variables.

The Uno Python API has no way to declare a constraint linear. Linear rows still have a
constant Jacobian that is never re-evaluated.

- **Library:** `unopy` (MIT)
- **Settings models:** {class}`gemseo_nlp.settings.UNO_IPM_Settings`,
  {class}`gemseo_nlp.settings.UNO_FILTERSQP_Settings`,
  {class}`gemseo_nlp.settings.UNO_FUNNELSQP_Settings`

### UNO_IPM

```{include} _generated/UNO_IPM_Settings.md
```

### UNO_FILTERSQP

```{include} _generated/UNO_FILTERSQP_Settings.md
```

### UNO_FUNNELSQP

```{include} _generated/UNO_FUNNELSQP_Settings.md
```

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
