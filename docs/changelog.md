# Changelog

## 0.1.0 (unreleased)

First version.

- Algorithms `IPOPT_LM` (cyipopt) and `TRUST_CONSTR` (SciPy). An exploratory Uno
  wrapper used for the benchmark report (branch `spike-2026-12`) was removed, because Uno
  ships its own GEMSEO plugin (`unopy.gemseo`).
- All constraints are stacked into one sparse block. Linear constraints
  (`MDOLinearFunction`) keep a constant Jacobian, and sparse Jacobians stay sparse
  (`_SUPPORT_SPARSE_JACOBIAN`).
- The solvers' KKT tests drive termination. GEMSEO's f/x criteria are off by default (unlike GEMSEO's SciPy algorithms),
  and `eq_tolerance` defaults to 1e-6.
- IPOPT installs without conda on Linux (apt), macOS (Homebrew) and Windows (COIN-OR
  binaries), with `IPOPTWINDIR` DLL handling.
- Benchmark suite and report: Hock–Schittkowski problems, scalable families and
  gemseo-benchmark data profiles.
