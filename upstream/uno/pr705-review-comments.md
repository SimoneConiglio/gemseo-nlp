# Draft review comments for `unopy.gemseo` (Uno PR #705)

Drafts only: nothing has been posted.

- **Code reviewed:** Uno `main` at commit `5f89e40506bdaa1bd94e9a713ee06e4e983d96dd` (2026-12-16), files `interfaces/Python/unopy/gemseo/uno.py` and `settings/base_uno_settings.py`.
- **Evidence:** the measured numbers come from our own wrapper of the same Uno presets (`ipopt` and `filtersqp`, L-BFGS Hessian), with unopy 0.4.17 and GEMSEO 6.3.3. They are not measurements of `unopy.gemseo` itself: its current code needs a newer Uno binary than the released 0.4.17, so it could not be run here.
- **Where to post:** #705 is already merged (commit `527c89d`), so a follow-up issue may get more attention than comments on the closed PR. The text works for either.

---

## Comment 1: sparse Jacobians never reach Uno

**Permalink:** <https://github.com/cvanaret/Uno/blob/5f89e40506bdaa1bd94e9a713ee06e4e983d96dd/interfaces/Python/unopy/gemseo/uno.py#L176>

> Thanks for this plugin! One thing I noticed: `_concatenate_constraints` is written to keep sparse Jacobians sparse, but `UnoOpt` does not tell GEMSEO it accepts them. GEMSEO converts every Jacobian to a dense array before the driver sees it, unless the library sets `_SUPPORT_SPARSE_JACOBIAN = True` (GEMSEO 6.3, `BaseDriverLibrary`). In GEMSEO 7.0.0rc0 the attribute is called `_support_sparse_jacobian`. Today only the LP and MILP libraries set it. So the `issparse` branch is never used, and Uno receives a fully dense constraint pattern.
>
> In our tests with the `ipopt` preset and L-BFGS on a problem with n = 3000 variables and m = 900 sparse constraints (5 non-zeros per row), setting the flag cut the time per evaluation from about 2.6 s to 0.05 s. IPOPT showed the same effect (5.5 s to 0.06 s).
>
> Suggestion: set both spellings on `UnoOpt`, e.g. in `_compat.py`. Add a test where a constraint returns a `scipy.sparse.csr_array` Jacobian and check that the merged Jacobian passed to `minimize` is still sparse.

## Comment 2: default equality tolerance is GEMSEO's generic 1e-2

**Permalink:** <https://github.com/cvanaret/Uno/blob/5f89e40506bdaa1bd94e9a713ee06e4e983d96dd/interfaces/Python/unopy/gemseo/settings/base_uno_settings.py#L11>

> `BaseUnoSettings` inherits `eq_tolerance` from `BaseDriverSettings`, where it defaults to **1e-2**. That is still the default in GEMSEO 7.0.0rc0. GEMSEO uses this tolerance to choose `OptimizationResult.x_opt` and to set `is_feasible`. With 1e-2, an earlier iterate that violates an equality by a few 1e-3 can be reported as the optimum when its objective is lower. We hit exactly this on HS007: GEMSEO returned an iterate with h(x) = 2.7e-3 and f below the true optimum, while the solver had converged to the right point. GEMSEO's SciPy algorithms override the default to 1e-6.
>
> Suggestion: set `eq_tolerance: NonNegativeFloat = Field(default=1e-6, ...)` in `BaseUnoSettings`.

## Comment 3: linear constraints could be passed as `LinearConstraint`

**Permalink:** <https://github.com/cvanaret/Uno/blob/5f89e40506bdaa1bd94e9a713ee06e4e983d96dd/interfaces/Python/unopy/gemseo/uno.py#L227>

> `_merge_constraints` treats an `MDOLinearFunction` like any other function, so its constant Jacobian is recomputed at every iterate. `unopy.scipy.minimize` already accepts `scipy.optimize.LinearConstraint`. Constraints whose `original` is an `MDOLinearFunction` could be passed that way, with the matrix read once at x₀ in the solver's space, i.e. after GEMSEO's normalization and the sign change.
>
> In our benchmark (n = 200, 30 paired instances), declaring the linear constraints this way left the iteration count unchanged. It reduced wall time to 0.56× of the generic declaration with the `ipopt` preset and 0.55× with `filtersqp` (Wilcoxon p < 1e-6). With costly adjoint Jacobians, the saving is one Jacobian evaluation per linear constraint per iteration.

## Comment 4 (question): stopping with `tol=1e-15`

**Permalink:** <https://github.com/cvanaret/Uno/blob/5f89e40506bdaa1bd94e9a713ee06e4e983d96dd/interfaces/Python/unopy/gemseo/uno.py#L240>

> A question rather than a request. `tol=1e-15` leaves stopping to GEMSEO, but GEMSEO's generic `ftol_*` and `xtol_*` default to 0. So in practice a run ends when Uno meets its acceptable-iterate criterion, or at `max_iter`. Have you compared the number of evaluations with Uno's own termination tolerances? For context, with Uno's KKT test at 1e-8, the `ipopt` preset needed a median of 24 objective evaluations plus gradients on a set of 14 Hock–Schittkowski problems plus Power2, from 10 starting points each. Making the Uno tolerances the documented default and keeping GEMSEO's criteria optional might be simpler for users. Happy to share the problem set if useful.
