# gemseo-nlp

**Scalable gradient-based local NLP solvers for [GEMSEO](https://gemseo.org) 6.3:
IPOPT and Uno with limited-memory Hessians, sparse constraint Jacobians and
linear-constraint handling.**

GEMSEO 6.3 has no built-in local solver that both scales to hundreds or thousands of
variables and constraints and handles nonlinear equality constraints:

- SLSQP is dense: O(n²) memory and O(n³) time. It timed out at n = 1000 and ran out of
  memory at n = 3000 in the benchmark.
- L-BFGS-B handles bounds only.
- MMA handles inequality constraints only.
- The Augmented Lagrangian is slow and fragile.

gemseo-nlp adds five algorithms to GEMSEO through its plugin mechanism:

| Algorithm | Method | Use it for |
|---|---|---|
| `IPOPT_LM` | IPOPT interior point, L-BFGS Hessian, sparse KKT | default for large problems with general constraints |
| `UNO_IPM` | Uno interior point, L-BFGS Hessian | same role as IPOPT_LM, installs from PyPI wheels |
| `UNO_FILTERSQP` | Uno trust-region filter SQP, L-BFGS Hessian | replacing SLSQP up to a few hundred variables |
| `UNO_FUNNELSQP` | Uno funnel SQP, L-BFGS Hessian | alternative to UNO_FILTERSQP |
| `TRUST_CONSTR` | SciPy trust-constr, dense BFGS | small and medium problems |

```python
from gemseo import execute_algo

result = execute_algo(problem, algo_name="IPOPT_LM", max_iter=1000)
```

In the benchmark (2,133 runs):
- IPOPT_LM and UNO_IPM solved every sparse instance up to 3000 variables and
  900 constraints in 1–4 s.
- On small Hock–Schittkowski problems they match SLSQP's success rate at about
  1.1× its cost.

See {doc}`benchmarks`.

```{toctree}
:maxdepth: 2
:caption: User guide

installation
usage
algorithms
design
benchmarks
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
development
changelog
```

```{toctree}
:maxdepth: 1
:caption: Background

REPORT
REVIEW
```
