# Follow-up issue for Uno (draft, not posted)

**Repository:** cvanaret/Uno
**Title:** `unopy.gemseo`: sparse Jacobians, equality tolerance and linear constraints (follow-up to #705)

---

Thanks for the GEMSEO plugin added in #705. We have been benchmarking local NLP solvers in GEMSEO and reviewed `unopy.gemseo` on `main` (`5f89e40`). Below are three changes that look small and that our measurements suggest are worth making, plus one question. Happy to open a PR for any of them if you agree with the direction.

**Context and caveat.** The numbers below come from our own wrapper of the same Uno presets (`ipopt` and `filtersqp`, L-BFGS Hessian), with unopy 0.4.17 and GEMSEO 6.3.3. We could not run `unopy.gemseo` itself: on `main` it needs a newer Uno binary than the released 0.4.17, and `unopy.Model(...)` raises `TypeError: incompatible constructor arguments`. The mechanisms described are in GEMSEO and apply to both wrappers.

### 1. Sparse Jacobians are made dense by GEMSEO before they reach Uno

`_concatenate_constraints` ([uno.py#L69](https://github.com/cvanaret/Uno/blob/5f89e40506bdaa1bd94e9a713ee06e4e983d96dd/interfaces/Python/unopy/gemseo/uno.py#L69)) keeps sparse Jacobians sparse. However, GEMSEO converts every Jacobian to a dense array before the driver sees it, unless the library opts in:

- GEMSEO 6.3: `_SUPPORT_SPARSE_JACOBIAN = True` (class attribute of `BaseDriverLibrary`, default `False`);
- GEMSEO 7.0.0rc0: the same switch is called `_support_sparse_jacobian`.

`UnoOpt` ([uno.py#L176](https://github.com/cvanaret/Uno/blob/5f89e40506bdaa1bd94e9a713ee06e4e983d96dd/interfaces/Python/unopy/gemseo/uno.py#L176)) sets neither. So the `issparse` branch is never taken, and Uno receives a fully dense constraint pattern.

Measured with the `ipopt` preset and L-BFGS on a problem with n = 3000 variables and m = 900 constraints (5 non-zeros per row), 30 evaluations:

| | time per evaluation |
|---|---|
| without the flag (dense) | 2.58 s |
| with the flag (sparse) | 0.05 s |

**Proposal:** set both attributes on `UnoOpt`, for example through `_compat.py`. Add a test where a constraint returns a `scipy.sparse.csr_array` Jacobian, checking that the Jacobian passed to `minimize` is still sparse. Note that the pattern must then stay fixed between iterations, or be checked.

### 2. `eq_tolerance` defaults to GEMSEO's generic 1e-2

`BaseUnoSettings` ([base_uno_settings.py#L11](https://github.com/cvanaret/Uno/blob/5f89e40506bdaa1bd94e9a713ee06e4e983d96dd/interfaces/Python/unopy/gemseo/settings/base_uno_settings.py#L11)) inherits `eq_tolerance` from `BaseDriverSettings`, where the default is **1e-2**; GEMSEO 7.0.0rc0 still uses that value. GEMSEO uses this tolerance to choose `OptimizationResult.x_opt` and to set `is_feasible`. GEMSEO's SciPy algorithms override it to 1e-6.

On HS007, with the 1e-2 default, GEMSEO reported an earlier iterate as the optimum: h(x) = 2.7e-3, and an objective of −1.73281, lower than the true optimum −√3 ≈ −1.73205. The solver itself had converged to the right point.

**Proposal:** `eq_tolerance: NonNegativeFloat = Field(default=1e-6, ...)` in `BaseUnoSettings`.

### 3. Pass `MDOLinearFunction` constraints as `LinearConstraint`

`_merge_constraints` ([uno.py#L121](https://github.com/cvanaret/Uno/blob/5f89e40506bdaa1bd94e9a713ee06e4e983d96dd/interfaces/Python/unopy/gemseo/uno.py#L121)) treats linear constraints like the others, so their constant Jacobian is recomputed at every iterate. `unopy.scipy.minimize` already accepts `scipy.optimize.LinearConstraint`.

Constraints whose `original` is an `MDOLinearFunction` could be passed that way, with the matrix read once at x₀ in the solver's space, i.e. after GEMSEO's normalization and the sign change for `positive_constraints`. The Jacobian of the preprocessed function at x₀ gives that matrix directly.

Measured on 30 paired instances (n = 200, linear plus nonlinear constraints), linear constraints declared linear versus treated generically:

| preset | iterations | wall time, linear / generic |
|---|---|---|
| `ipopt` | unchanged (cost ratio 1.00) | 0.56 (Wilcoxon p = 2e-9) |
| `filtersqp` | unchanged (cost ratio 1.05) | 0.55 (Wilcoxon p = 2e-7) |

With expensive (adjoint) Jacobians, the saving is one Jacobian evaluation per linear constraint per iteration.

### 4. Question: stopping with `tol=1e-15`

`_run` ([uno.py#L240](https://github.com/cvanaret/Uno/blob/5f89e40506bdaa1bd94e9a713ee06e4e983d96dd/interfaces/Python/unopy/gemseo/uno.py#L240)) sets `tol=1e-15` and leaves stopping to GEMSEO. GEMSEO's generic `ftol_*` and `xtol_*` default to 0, though, so in practice a run ends on Uno's acceptable-iterate threshold or on `max_iter`. Have you compared the number of evaluations with Uno's own termination tolerances?

For reference, with Uno's KKT tolerances at 1e-8 the `ipopt` preset needed a median of 24 objective evaluations plus gradients on 14 Hock–Schittkowski problems plus Power2 (10 starting points each). We can share the problem set and harness if useful.

cc François Gallard
