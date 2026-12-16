"""Smoke test: existing GEMSEO solvers on Power2 (ineq+eq) and Rosenbrock."""
import logging; logging.disable(logging.WARNING)
from gemseo import execute_algo
from gemseo.problems.optimization.power_2 import Power2
from gemseo.problems.optimization.rosenbrock import Rosenbrock
for name, mk in [("Power2", Power2), ("Rosenbrock", Rosenbrock)]:
    for algo in ["SLSQP", "NLOPT_SLSQP", "IPOPT_LM", "UNO_FILTERSQP", "UNO_FUNNELSQP", "UNO_IPM", "TRUST_CONSTR", "L-BFGS-B", "Augmented_Lagrangian_order_1", "NLOPT_MMA", "MMA"]:
        p = mk()
        try:
            kw = {"sub_algorithm_name": "L-BFGS-B", "sub_algorithm_settings": {"max_iter": 300}} if algo.startswith("Aug") else {}
            r = execute_algo(p, algo_name=algo, max_iter=300, **kw)
            print(f"{name:10s} {algo:30s} f={r.f_opt:.6g} feas={r.is_feasible} n_db={len(p.database)} msg={str(r.message)[:50]}")
        except Exception as e:
            print(f"{name:10s} {algo:30s} SKIP {type(e).__name__}: {str(e)[:80]}")
