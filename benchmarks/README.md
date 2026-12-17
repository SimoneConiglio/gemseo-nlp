# Benchmarks

The problem library, measurement harness, experiments (E1–E6), analysis and stored
results behind `docs/REPORT.md`. See the "Development" page of the documentation for
how to run them.

**Uno results.** The UNO_* rows and curves come from an exploratory Uno wrapper that was
part of gemseo-nlp when the report was written. gemseo-nlp no longer ships it, because
Uno has its own GEMSEO plugin (`unopy.gemseo`, on Uno's main branch, not yet released on
PyPI). To rerun those configurations, check out the branch `spike-2026-12`. On the current
code, `python -m nlpbench.experiments` skips algorithms that are not installed.

`probes/uno_hs071.py` and `probes/exc_propagation.py` call `unopy` directly. They
document Uno behaviour observed during the spike: solving HS071 with an L-BFGS Hessian,
and swallowing exceptions raised in callbacks.
