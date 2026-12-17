"""IPOPT through the low-level cyipopt interface, with a limited-memory Hessian."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

from gemseo.algos.design_space_utils import get_value_and_bounds
from gemseo.algos.opt.base_optimization_library import BaseOptimizationLibrary
from gemseo.algos.opt.base_optimization_library import OptimizationAlgorithmDescription
from numpy import clip
from numpy import isfinite
from numpy import where

from gemseo_nlp._stacked_nlp import StackedNLP
from gemseo_nlp._stacked_nlp import TerminationGuard
from gemseo_nlp.settings.ipopt import IPOPT_LM_Settings

if TYPE_CHECKING:
    from gemseo.algos.optimization_problem import OptimizationProblem

_INF = 1e20


def import_cyipopt():
    """Import cyipopt, making IPOPT's DLLs findable on Windows.

    Since Python 3.8, Windows does not use PATH to find the DLLs an extension module
    depends on. When cyipopt was built against the official COIN-OR binaries
    (no conda), set ``IPOPTWINDIR`` to the unpacked IPOPT folder: its ``bin``
    directory is registered with :func:`os.add_dll_directory` before the import.
    """
    import os
    import sys

    if sys.platform == "win32":
        root = os.environ.get("IPOPTWINDIR")
        if root and os.path.isdir(os.path.join(root, "bin")):
            os.add_dll_directory(os.path.join(root, "bin"))
    import cyipopt

    return cyipopt  # beyond IPOPT's default nlp_{lower,upper}_bound_inf (1e19)


@dataclass
class CyIpoptAlgorithmDescription(OptimizationAlgorithmDescription):
    """The description of an IPOPT algorithm."""

    library_name: str = "cyipopt"


class CyIpoptLibrary(BaseOptimizationLibrary[IPOPT_LM_Settings]):
    """IPOPT with a sparse stacked constraint Jacobian and an L-BFGS Hessian."""

    _SUPPORT_SPARSE_JACOBIAN: ClassVar[bool] = True
    """Keep sparse Jacobians sparse (GEMSEO densifies them otherwise)."""

    _support_sparse_jacobian: ClassVar[bool] = True
    """The same switch under its GEMSEO 7 name."""

    ALGORITHM_INFOS: ClassVar[dict[str, CyIpoptAlgorithmDescription]] = {
        "IPOPT_LM": CyIpoptAlgorithmDescription(
            algorithm_name="IPOPT_LM",
            internal_algorithm_name="ipopt",
            description="IPOPT interior point, limited-memory Hessian (cyipopt).",
            handle_equality_constraints=True,
            handle_inequality_constraints=True,
            require_gradient=True,
            positive_constraints=False,
            website="https://coin-or.github.io/Ipopt/",
            Settings=IPOPT_LM_Settings,
        )
    }

    def _run(self, problem: OptimizationProblem) -> tuple[str, Any]:
        cyipopt = import_cyipopt()

        settings = self._settings
        x_0, lower, upper = get_value_and_bounds(
            problem.design_space, settings.normalize_design_space
        )
        nlp = StackedNLP(problem, x_0, lower, upper)
        guard = TerminationGuard()

        class _Callbacks:
            objective = staticmethod(guard.wrap(nlp.objective))
            gradient = staticmethod(guard.wrap(nlp.gradient))
            constraints = staticmethod(guard.wrap(nlp.constraints))
            jacobian = staticmethod(guard.wrap(nlp.jacobian_values))

            @staticmethod
            def jacobianstructure():
                return nlp.jac_rows, nlp.jac_cols

        ipopt_problem = cyipopt.Problem(
            n=nlp.n,
            m=nlp.m,
            problem_obj=_Callbacks(),
            lb=where(isfinite(lower), lower, -_INF),
            ub=where(isfinite(upper), upper, _INF),
            cl=clip(nlp.lower, -_INF, _INF),
            cu=clip(nlp.upper, -_INF, _INF),
        )
        options = {
            "sb": "yes",
            "hessian_approximation": "limited-memory",
            "limited_memory_max_history": settings.limited_memory_max_history,
            "tol": settings.tol,
            "acceptable_tol": settings.acceptable_tol,
            "constr_viol_tol": settings.constr_viol_tol,
            "max_iter": settings.max_solver_iter,
            "mu_strategy": settings.mu_strategy,
            "linear_solver": settings.linear_solver,
            "print_level": settings.print_level,
            "bound_relax_factor": settings.bound_relax_factor,
        }
        if settings.declare_linear_constraints:
            if nlp.equality_jacobian_is_constant:
                options["jac_c_constant"] = "yes"
            if nlp.inequality_jacobian_is_constant:
                options["jac_d_constant"] = "yes"
        options.update(settings.ipopt_options)
        for name, value in options.items():
            ipopt_problem.add_option(name, value)

        _, info = ipopt_problem.solve(x_0)
        guard.reraise()
        message = info["status_msg"]
        if isinstance(message, bytes):
            message = message.decode()
        return message, info["status"]
