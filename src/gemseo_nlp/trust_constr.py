"""SciPy trust-constr with linear constraints passed as LinearConstraint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

from gemseo.algos.design_space_utils import get_value_and_bounds
from gemseo.algos.opt.base_optimization_library import BaseOptimizationLibrary
from gemseo.algos.opt.base_optimization_library import OptimizationAlgorithmDescription
from numpy import concatenate
from scipy.optimize import BFGS
from scipy.optimize import SR1
from scipy.optimize import Bounds
from scipy.optimize import LinearConstraint
from scipy.optimize import NonlinearConstraint
from scipy.optimize import minimize
from scipy.sparse import csr_array
from scipy.sparse import vstack

from gemseo_nlp._stacked_nlp import StackedNLP
from gemseo_nlp.settings.trust_constr import TRUST_CONSTR_Settings

if TYPE_CHECKING:
    from gemseo.algos.optimization_problem import OptimizationProblem


@dataclass
class TrustConstrAlgorithmDescription(OptimizationAlgorithmDescription):
    """The description of trust-constr."""

    library_name: str = "SciPy trust-constr"


class TrustConstrLibrary(BaseOptimizationLibrary[TRUST_CONSTR_Settings]):
    """SciPy trust-constr (Byrd-Omojokun SQP / barrier trust region)."""

    _SUPPORT_SPARSE_JACOBIAN: ClassVar[bool] = True
    """Keep sparse Jacobians sparse (GEMSEO densifies them otherwise)."""

    _support_sparse_jacobian: ClassVar[bool] = True
    """The same switch under its GEMSEO 7 name."""

    ALGORITHM_INFOS: ClassVar[dict[str, TrustConstrAlgorithmDescription]] = {
        "TRUST_CONSTR": TrustConstrAlgorithmDescription(
            algorithm_name="TRUST_CONSTR",
            internal_algorithm_name="trust-constr",
            description="SciPy trust-constr with dense quasi-Newton Hessian.",
            handle_equality_constraints=True,
            handle_inequality_constraints=True,
            require_gradient=True,
            positive_constraints=False,
            website="https://docs.scipy.org/doc/scipy/reference/optimize.minimize-trustconstr.html",
            Settings=TRUST_CONSTR_Settings,
        )
    }

    def _run(self, problem: OptimizationProblem) -> tuple[str, Any]:
        settings = self._settings
        x_0, lower, upper = get_value_and_bounds(
            problem.design_space, settings.normalize_design_space
        )
        nlp = StackedNLP(problem, x_0, lower, upper)
        hessian = BFGS if settings.quasi_newton == "BFGS" else SR1
        declare = settings.declare_linear_constraints
        linear = [b for b in nlp.blocks if b.is_linear and declare]
        nonlinear = [b for b in nlp.blocks if not (b.is_linear and declare)]

        def objective(x):
            # Keep GEMSEO's database complete: linear constraints are handled by
            # SciPy internally, evaluate them here (cheap) at each new point.
            for block in linear:
                block.function.evaluate(x)
            return nlp.objective(x)

        constraints = []
        if linear:
            matrix = vstack([
                csr_array(
                    (b.constant_values, (b.rows, b.cols)), shape=(b.size, nlp.n)
                )
                for b in linear
            ]).tocsr()
            c_0 = concatenate([b.function.evaluate(x_0).ravel() for b in linear])
            offset = c_0 - matrix @ x_0
            lb = concatenate([nlp.lower[b.row_offset : b.row_offset + b.size] for b in linear])
            ub = concatenate([nlp.upper[b.row_offset : b.row_offset + b.size] for b in linear])
            constraints.append(LinearConstraint(matrix, lb - offset, ub - offset))
        if nonlinear:

            def values(x):
                return concatenate([b.function.evaluate(x).ravel() for b in nonlinear])

            def jacobian(x):
                return vstack([
                    csr_array(
                        (nlp._block_jacobian_values(b, x), (b.rows, b.cols)),
                        shape=(b.size, nlp.n),
                    )
                    for b in nonlinear
                ]).tocsr()

            lb = concatenate([nlp.lower[b.row_offset : b.row_offset + b.size] for b in nonlinear])
            ub = concatenate([nlp.upper[b.row_offset : b.row_offset + b.size] for b in nonlinear])
            constraints.append(
                NonlinearConstraint(values, lb, ub, jac=jacobian, hess=hessian())
            )

        result = minimize(
            objective,
            x_0,
            method="trust-constr",
            jac=nlp.gradient,
            hess=hessian(),
            bounds=Bounds(lower, upper),
            constraints=constraints,
            options={
                "gtol": settings.gtol,
                "xtol": settings.xtol,
                "barrier_tol": settings.barrier_tol,
                "maxiter": settings.max_solver_iter,
                "verbose": 0,
            },
        )
        return result.message, result.status
