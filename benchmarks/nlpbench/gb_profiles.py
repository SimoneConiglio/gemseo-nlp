"""Data profiles with gemseo-benchmark 5.0 on the Hock-Schittkowski + Power2 group.

Targets per problem: f* + (f(x0) - f*) * 10^-k, k = 1..8 (known optima), feasibility
measured by gemseo-benchmark from GEMSEO's database with the problems' tolerances.
The UNO_* curves of the published figure come from the exploratory Uno wrapper of
branch ``spike-2026-12``; it is no longer part of gemseo-nlp.
The Augmented Lagrangian is not included: its sub-problems are evaluated outside the
top-level database that gemseo-benchmark reads, so its history would be incomplete.
"""

from __future__ import annotations

import logging
import os
import sys
from functools import partial
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
logging.disable(logging.WARNING)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from gemseo_benchmark.algorithms.algorithm_configuration import AlgorithmConfiguration  # noqa: E402
from gemseo_benchmark.algorithms.algorithms_configurations import AlgorithmsConfigurations  # noqa: E402
from gemseo_benchmark.benchmarker.benchmarker import Benchmarker  # noqa: E402
from gemseo_benchmark.data_profiles.target_values import TargetValues  # noqa: E402
from gemseo_benchmark.problems.optimization_problem_configuration import (  # noqa: E402
    OptimizationProblemConfiguration,
)
from gemseo_benchmark.problems.problems_group import ProblemsGroup  # noqa: E402

import gemseo_nlp  # noqa: E402,F401
from gemseo.algos.opt.factory import OptimizationLibraryFactory  # noqa: E402
from nlpbench import problems as P  # noqa: E402
from nlpbench.experiments import HS  # noqa: E402
from nlpbench.harness import make_spec  # noqa: E402
from nlpbench.harness import starting_point  # noqa: E402

N_STARTS = 5
OUT = Path("results/gemseo_benchmark")


def settings(algo, **kw):
    factory = OptimizationLibraryFactory()
    lib = factory.create(algo)
    return lib.ALGORITHM_INFOS[algo].Settings(max_iter=1000, **kw)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    configs = AlgorithmsConfigurations(
        AlgorithmConfiguration(settings("SLSQP"), "SLSQP"),
        AlgorithmConfiguration(settings("NLOPT_SLSQP"), "NLOPT_SLSQP"),
        AlgorithmConfiguration(settings("IPOPT_LM"), "IPOPT_LM"),
        AlgorithmConfiguration(settings("TRUST_CONSTR"), "TRUST_CONSTR"),
    )
    problems = []
    for key in HS:
        spec = make_spec(key)
        f0 = float(spec.f(spec.x0))
        fstar = spec.f_opt
        gap = max(abs(f0 - fstar), 1.0)
        targets = TargetValues([fstar + gap * 10.0 ** (-k) for k in range(1, 9)],
                               infeasibility_measures=[0.0] * 8)
        config = OptimizationProblemConfiguration(
            key, partial(P.to_gemseo_picklable, key), target_values=targets,
            optimum=fstar, description=f"{key} (Hock-Schittkowski / GEMSEO)")
        config.starting_points = [starting_point(spec, s) for s in range(N_STARTS)]
        problems.append(config)
    group = ProblemsGroup("HS", problems, "Hock-Schittkowski subset and GEMSEO Power2")
    results = Benchmarker(OUT / "histories", OUT / "results.json").execute(
        problems, configs, n_processes=1)
    group.compute_data_profile(configs, results, show=False,
                               plot_path=OUT / "data_profile_HS.png",
                               infeasibility_tolerance=1e-6, use_abscissa_log_scale=True)
    print("data profile written to", OUT / "data_profile_HS.png")


if __name__ == "__main__":
    sys.exit(main())
