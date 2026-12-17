"""Definition of the benchmark experiments (task lists) and their launcher.

Usage: python -m nlpbench.experiments E1 [E2 ...]   (results in results/<E>.jsonl)
"""

from __future__ import annotations

import sys
from pathlib import Path

from nlpbench.harness import run_many

HS = ["HS006", "HS007", "HS010", "HS011", "HS014", "HS021", "HS028", "HS035", "HS040",
      "HS043", "HS048", "HS065", "HS071", "HS076", "Power2"]
CONSTRAINED = ["SLSQP", "AL1+L-BFGS-B", "IPOPT_LM", "UNO_FILTERSQP", "UNO_IPM", "TRUST_CONSTR"]
NS = [10, 30, 100, 300, 1000, 3000]


def budget(n):
    return int(min(30000, max(5000, 10 * n)))


def tasks(exp):
    out = []
    if exp == "E1":  # small problems, known optima, 10 starting points
        for p in HS:
            for s in range(10):
                for a in CONSTRAINED + ["NLOPT_SLSQP", "UNO_FUNNELSQP"]:
                    out.append(dict(problem=p, algo=a, seed=s, budget=5000, timeout=120))
    elif exp == "E2":  # scaling in n (m proportional to n)
        for n in NS:
            for s in range({10: 3, 30: 3, 100: 3, 300: 3, 1000: 2, 3000: 1}[n]):
                for a in CONSTRAINED:
                    out.append(dict(problem=f"chained:{n}:{n - 2}", algo=a, seed=s,
                                    budget=budget(n), timeout=300))
                    k = max(1, n // 10)
                    out.append(dict(problem=f"sqc:{n}:{k}:{k}:{k}:{s}", algo=a, seed=0,
                                    budget=budget(n), timeout=300))
    elif exp == "E3":  # scaling in m at fixed n = 500
        for k in [1, 3, 10, 30, 100, 300]:
            for s in range(3):
                for a in CONSTRAINED:
                    out.append(dict(problem=f"sqc:500:{k}:{k}:{k}:{s}", algo=a, seed=0,
                                    budget=budget(500), timeout=300))
    elif exp == "E4":  # linear constraints declared linear vs as generic functions
        for lin in [20, 100, 400]:
            for s in range(5):
                for a in ["IPOPT_LM", "UNO_FILTERSQP", "UNO_IPM", "TRUST_CONSTR", "SLSQP"]:
                    for decl in (True, False):
                        for prob in (f"sqc:200:0:0:{lin}:{s}", f"sqc:200:20:20:{lin}:{s}"):
                            out.append(dict(problem=prob, algo=a, seed=0, declare_linear=decl,
                                            budget=5000, timeout=300))
    elif exp == "E5":  # bound-constrained only
        for n in [10, 100, 1000]:
            for s in range(10):
                for a in ["L-BFGS-B", "L-BFGS-B(tight)", "TNC", "SLSQP", "IPOPT_LM",
                          "UNO_FILTERSQP", "UNO_IPM", "TRUST_CONSTR"]:
                    if a == "TRUST_CONSTR" and n > 100:
                        continue
                    out.append(dict(problem=f"brosen:{n}:{s}", algo=a, seed=0,
                                    budget=budget(n), timeout=300))
    elif exp == "E6":  # settings sensitivity of the limited-memory interior-point solvers
        variants = [
            ("IPOPT_LM", "default", {}),
            ("IPOPT_LM", "mu=adaptive", {"mu_strategy": "adaptive"}),
            ("IPOPT_LM", "history=20", {"limited_memory_max_history": 20}),
            ("IPOPT_LM", "adaptive+h20", {"mu_strategy": "adaptive", "limited_memory_max_history": 20}),
            ("UNO_IPM", "default", {}),
            ("UNO_IPM", "memory=20", {"quasi_newton_memory_size": 20}),
            ("L-BFGS-B(tight)", "default", {}),
            ("SLSQP", "default", {}),
        ]
        for s in range(10):
            for a, label, st in variants:
                out.append(dict(problem=f"brosen:100:{s}", algo=a, variant=label, settings=st,
                                seed=0, budget=10000, timeout=300))
                if a != "L-BFGS-B(tight)" and s < 5:
                    out.append(dict(problem=f"sqc:300:30:30:30:{s}", algo=a, variant=label,
                                    settings=st, seed=0, budget=5000, timeout=300))
    for t in out:
        t["exp"] = exp
        t["id"] = "|".join(str(t.get(k)) for k in ("exp", "problem", "algo", "seed", "declare_linear", "variant"))
    return out


def available(task_list):
    """Drop tasks whose algorithm is not registered in GEMSEO.

    The experiments below are the ones run for the report (branch ``spike-2026-12``).
    The UNO_* configurations used an exploratory Uno wrapper that gemseo-nlp no
    longer ships (Uno has its own GEMSEO plugin, ``unopy.gemseo``); check out the
    tag to rerun them.
    """
    from gemseo.algos.opt.factory import OptimizationLibraryFactory

    from nlpbench.harness import ALGORITHMS

    registered = set(OptimizationLibraryFactory().algorithms)
    kept = [t for t in task_list if ALGORITHMS[t["algo"]]["algo_name"] in registered]
    skipped = sorted({t["algo"] for t in task_list} - {t["algo"] for t in kept})
    if skipped:
        print(f"skipping unavailable algorithms: {', '.join(skipped)}", flush=True)
    return kept


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    for exp in sys.argv[1:]:
        print(f"=== {exp}", flush=True)
        run_many(available(tasks(exp)), f"results/{exp}.jsonl", processes=1 if exp == "E6" else 3)
