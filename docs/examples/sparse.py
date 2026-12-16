"""Large sparse problem: n = 2000 variables, m = 1000 nonlinear equality constraints
with SciPy sparse Jacobians (3 non-zeros per row).

Run: python docs/examples/sparse.py
"""

from __future__ import annotations

import time

import numpy as np
from gemseo import execute_algo
from gemseo.algos.design_space import DesignSpace
from gemseo.algos.optimization_problem import OptimizationProblem
from gemseo.core.mdo_functions.mdo_function import MDOFunction
from scipy.sparse import csr_array

N, M = 2000, 1000
TARGET = np.linspace(-1.0, 1.0, N)
ROWS = np.repeat(np.arange(M), 3)
COLS = np.stack([np.arange(M), np.arange(M) + 1, np.arange(M) + 2], axis=1).ravel()


def objective(x):
    return float(np.sum((x - TARGET) ** 2))


def objective_gradient(x):
    return 2.0 * (x - TARGET)


def constraints(x):
    """h_k(x) = x_k + x_{k+1} + 0.1 x_{k+2}^3 - 0.5 = 0, k = 0..M-1."""
    k = np.arange(M)
    return x[k] + x[k + 1] + 0.1 * x[k + 2] ** 3 - 0.5


def constraints_jacobian(x):
    """Return a SciPy sparse matrix: gemseo-nlp keeps it sparse."""
    k = np.arange(M)
    values = np.stack([np.ones(M), np.ones(M), 0.3 * x[k + 2] ** 2], axis=1).ravel()
    return csr_array((values, (ROWS, COLS)), shape=(M, N))


if __name__ == "__main__":
    for algo in ["IPOPT_LM", "UNO_IPM"]:
        design_space = DesignSpace()
        design_space.add_variable("x", N, lower_bound=-2.0, upper_bound=2.0, value=0.0)
        problem = OptimizationProblem(design_space)
        problem.objective = MDOFunction(objective, "f", jac=objective_gradient)
        problem.add_constraint(
            MDOFunction(constraints, "h", jac=constraints_jacobian), constraint_type="eq"
        )
        start = time.perf_counter()
        result = execute_algo(problem, algo_name=algo, max_iter=500, log_problem=False)
        print(f"{algo}: f = {result.f_opt:.6f}, feasible = {result.is_feasible}, "
              f"{len(problem.database)} iterations, {time.perf_counter() - start:.2f} s")
