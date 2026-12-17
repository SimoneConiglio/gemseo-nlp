# Development

## Repository layout

| Path | Content |
|---|---|
| `src/gemseo_nlp/` | the plugin |
| `tests/` | unit tests: problems with known optima, linear and sparse handling, termination |
| `benchmarks/nlpbench/` | problem library, measurement harness, experiments E1–E6, analysis, gemseo-benchmark data profiles |
| `benchmarks/results/` | raw results (JSON lines), tables (`report/RESULTS.md`) and figures |
| `benchmarks/probes/` | small scripts used to check solver behaviour |
| `docs/` | this documentation (Sphinx, MyST Markdown) and the example scripts |

## Tests

```bash
pip install -e ".[ipopt,test]"
python -m pytest
```

Tests of IPOPT_LM are skipped when cyipopt is not installed.
Set `GEMSEO_NLP_REQUIRE_ALL_BACKENDS=1` to make them fail instead; the CI jobs that
install every backend do this.

## Documentation

```bash
pip install -e ".[docs]"
sphinx-build -W -b html docs docs/_build/html
```

Set `GEMSEO_NLP_DOCS_OFFLINE=1` to build without network access. This skips the
cross-links to the Python, NumPy and SciPy documentation. The settings tables
and figures are generated into `docs/_generated/` at build time.

## Benchmarks

```bash
cd benchmarks
python -m nlpbench.experiments E1 E2 E3 E4 E5 E6   # results/<E>.jsonl, resumable
python -m nlpbench.gb_profiles                      # gemseo-benchmark data profiles
python -m nlpbench.analyze                          # results/report/RESULTS.md and figures
```

Each run is a separate process that is killed at its time limit. E2 and E3 at
n ≥ 1000 take a few hours on 4 cores. SLSQP at n = 3000 needs more than 11 GB of
memory.

## Continuous integration

`.github/workflows/tests.yml` runs these jobs:

| Job | What it runs |
|---|---|
| Linux, Python 3.10–3.13 | IPOPT from apt, cyipopt compiled by pip |
| macOS | IPOPT from Homebrew |
| Windows | official COIN-OR IPOPT binaries through `IPOPTWINDIR` |
| macOS and Windows, pip only | TRUST_CONSTR only, IPOPT tests skipped |
| Package | `python -m build` and `twine check` |

`.github/workflows/docs.yml` builds the documentation on every push and pull request,
with warnings as errors, and publishes it to GitHub Pages from `main`:
<https://simoneconiglio.github.io/gemseo-nlp/>.

`.github/workflows/publish.yml` publishes to PyPI on a GitHub release, using trusted
publishing.

## Adding a solver

1. Write a `BaseOptimizationLibrary` subclass with an `ALGORITHM_INFOS` entry:
   `require_gradient=True`, `positive_constraints=False`, and
   `_SUPPORT_SPARSE_JACOBIAN = True`.
2. Write a settings model deriving from `BaseNLPSettings`, with `_TARGET_CLASS_NAME`
   set to the algorithm name.
3. In `_run`, build a {class}`~gemseo_nlp._stacked_nlp.StackedNLP` from the problem and
   the starting point. Wrap the callbacks with a
   {class}`~gemseo_nlp._stacked_nlp.TerminationGuard`, and call `guard.reraise()` after
   the solve.
4. Add the algorithm to `ALGOS` and `_BACKEND` in `tests/test_algorithms.py`.
