# gemseo-nlp

**Scalable gradient-based local NLP solvers for [GEMSEO](https://gemseo.org) 6.3:
IPOPT with a limited-memory Hessian, sparse constraint Jacobians and
linear-constraint handling.**

GEMSEO 6.3 has no built-in local solver that both scales to hundreds or thousands of
variables and constraints and handles nonlinear equality constraints:

- SLSQP is dense: O(n²) memory and O(n³) time. It timed out at n = 1000 and ran out of
  memory at n = 3000 in the benchmark.
- L-BFGS-B handles bounds only.
- MMA handles inequality constraints only.
- The Augmented Lagrangian is slow and fragile.

gemseo-nlp adds two algorithms to GEMSEO through its plugin mechanism:

| Algorithm | Method | Use it for |
|---|---|---|
| `IPOPT_LM` | IPOPT interior point, L-BFGS Hessian, sparse KKT | large problems with general constraints |
| `TRUST_CONSTR` | SciPy trust-constr, dense BFGS | small and medium problems, no extra dependency |

For Uno, use the GEMSEO plugin that ships with Uno itself, `unopy.gemseo`. It is on Uno's main branch and not yet in a PyPI release of unopy.

```python
from gemseo import execute_algo

result = execute_algo(problem, algo_name="IPOPT_LM", max_iter=1000)
```

In the benchmark (2,133 runs):
- IPOPT_LM solved every sparse instance up to 3000 variables and 900 constraints
  in 1–4 s.
- On small Hock–Schittkowski problems it matches SLSQP's success rate at 1.09× its
  cost.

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
