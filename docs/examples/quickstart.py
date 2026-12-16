"""Quickstart: a small problem with a nonlinear equality, a nonlinear inequality,
a linear inequality and bounds, solved with IPOPT_LM and UNO_IPM.

Run: python docs/examples/quickstart.py
"""

from __future__ import annotations

import numpy as np
from gemseo import execute_algo
from gemseo.algos.design_space import DesignSpace
from gemseo.algos.optimization_problem import OptimizationProblem
from gemseo.core.mdo_functions.mdo_function import MDOFunction
from gemseo.core.mdo_functions.mdo_linear_function import MDOLinearFunction


def create_problem() -> OptimizationProblem:
    """Hock-Schittkowski 71 plus a linear constraint x0 + x1 <= 6."""
    design_space = DesignSpace()
    design_space.add_variable(
        "x", 4, lower_bound=1.0, upper_bound=5.0, value=np.array([1.0, 5.0, 5.0, 1.0])
    )
    problem = OptimizationProblem(design_space)
    problem.objective = MDOFunction(
        lambda x: x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2],
        "f",
        jac=lambda x: np.array([
            x[0] * x[3] + x[3] * (x[0] + x[1] + x[2]),
            x[0] * x[3],
            x[0] * x[3] + 1.0,
            x[0] * (x[0] + x[1] + x[2]),
        ]),
    )
    # Nonlinear inequality g(x) <= 0 (GEMSEO convention): 25 - prod(x) <= 0.
    problem.add_constraint(
        MDOFunction(
            lambda x: np.array([25.0 - np.prod(x)]),
            "g",
            jac=lambda x: -np.array([[np.prod(x) / xi for xi in x]]),
        ),
        constraint_type="ineq",
    )
    # Nonlinear equality h(x) = 0: ||x||^2 - 40 = 0.
    problem.add_constraint(
        MDOFunction(lambda x: np.array([x @ x - 40.0]), "h", jac=lambda x: 2 * x[None, :]),
        constraint_type="eq",
    )
    # Linear inequality A x + b <= 0, declared linear: its Jacobian is never re-evaluated.
    problem.add_constraint(
        MDOLinearFunction(np.array([[1.0, 1.0, 0.0, 0.0]]), "lin", value_at_zero=np.array([-6.0])),
        constraint_type="ineq",
    )
    return problem


if __name__ == "__main__":
    import gemseo_nlp  # noqa: F401  (registers nothing by itself: the entry point does)
    from gemseo_nlp.settings import IPOPT_LM_Settings

    # 1. Algorithm name and keyword settings.
    result = execute_algo(create_problem(), algo_name="UNO_IPM", max_iter=200)
    print("UNO_IPM ", result.f_opt, result.x_opt)

    # 2. A Pydantic settings model (validated, auto-completed by IDEs).
    settings = IPOPT_LM_Settings(max_iter=200, mu_strategy="adaptive")
    result = execute_algo(create_problem(), settings_model=settings)
    print("IPOPT_LM", result.f_opt, result.x_opt)
