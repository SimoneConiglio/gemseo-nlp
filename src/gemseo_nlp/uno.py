"""Uno (unified SQP / interior-point NLP solver) through unopy, L-BFGS Hessian."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

from gemseo.algos.design_space_utils import get_value_and_bounds
from gemseo.algos.opt.base_optimization_library import BaseOptimizationLibrary
from gemseo.algos.opt.base_optimization_library import OptimizationAlgorithmDescription

from gemseo_nlp._stacked_nlp import StackedNLP
from gemseo_nlp._stacked_nlp import TerminationGuard
from gemseo_nlp.settings.uno import BaseUnoSettings
from gemseo_nlp.settings.uno import UNO_FILTERSQP_Settings
from gemseo_nlp.settings.uno import UNO_FUNNELSQP_Settings
from gemseo_nlp.settings.uno import UNO_IPM_Settings

if TYPE_CHECKING:
    from gemseo.algos.optimization_problem import OptimizationProblem


@dataclass
class UnoAlgorithmDescription(OptimizationAlgorithmDescription):
    """The description of an Uno algorithm."""

    library_name: str = "Uno"


def _description(name: str, preset: str, text: str, settings) -> UnoAlgorithmDescription:
    return UnoAlgorithmDescription(
        algorithm_name=name,
        internal_algorithm_name=preset,
        description=text,
        handle_equality_constraints=True,
        handle_inequality_constraints=True,
        require_gradient=True,
        positive_constraints=False,
        website="https://github.com/cvanaret/Uno",
        Settings=settings,
    )


class UnoLibrary(BaseOptimizationLibrary[BaseUnoSettings]):
    """Uno algorithms with sparse stacked constraint Jacobian and L-BFGS Hessian."""

    _SUPPORT_SPARSE_JACOBIAN: ClassVar[bool] = True
    """Keep sparse Jacobians sparse (GEMSEO densifies them otherwise)."""

    ALGORITHM_INFOS: ClassVar[dict[str, UnoAlgorithmDescription]] = {
        "UNO_FILTERSQP": _description(
            "UNO_FILTERSQP", "filtersqp", "Uno trust-region filter SQP (L-BFGS).",
            UNO_FILTERSQP_Settings,
        ),
        "UNO_FUNNELSQP": _description(
            "UNO_FUNNELSQP", "funnelsqp", "Uno funnel SQP (L-BFGS).",
            UNO_FUNNELSQP_Settings,
        ),
        "UNO_IPM": _description(
            "UNO_IPM", "ipopt", "Uno filter line-search interior point (L-BFGS).",
            UNO_IPM_Settings,
        ),
    }

    def _run(self, problem: OptimizationProblem) -> tuple[str, Any]:
        import unopy

        settings = self._settings
        x_0, lower, upper = get_value_and_bounds(
            problem.design_space, settings.normalize_design_space
        )
        nlp = StackedNLP(problem, x_0, lower, upper)
        guard = TerminationGuard()

        model = unopy.Model(
            unopy.PROBLEM_NONLINEAR, nlp.n, lower, upper, unopy.ZERO_BASED_INDEXING
        )
        objective = guard.wrap(nlp.objective)
        gradient = guard.wrap(nlp.gradient)
        constraints = guard.wrap(nlp.constraints)
        jacobian = guard.wrap(nlp.jacobian_values)

        def gradient_out(x, out):
            out[:] = gradient(x)

        model.set_objective(unopy.MINIMIZE, objective, gradient_out)
        if nlp.m:

            def constraints_out(x, out):
                out[:] = constraints(x)

            def jacobian_out(x, out):
                out[:] = jacobian(x)

            model.set_constraints(
                nlp.m, constraints_out, nlp.lower, nlp.upper, nlp.nnz,
                nlp.jac_rows, nlp.jac_cols, jacobian_out,
            )
        model.set_initial_primal_iterate(x_0)

        solver = unopy.UnoSolver()
        solver.set_preset(settings.preset)
        options = {
            "hessian_model": settings.hessian_model,
            "quasi_newton_memory_size": settings.quasi_newton_memory_size,
            "primal_tolerance": settings.primal_tolerance,
            "dual_tolerance": settings.dual_tolerance,
            "max_iterations": settings.max_solver_iter,
            "logger": settings.logger,
        }
        options.update(settings.uno_options)
        for name, value in options.items():
            solver.set_option(name, value)
        # Uno treats callback exceptions as evaluation errors: stop it explicitly.
        solver.set_termination_callback(lambda *args: guard.exception is not None)

        result = solver.optimize(model)
        guard.reraise()
        return (
            f"{result.optimization_status.name}: {result.solution_status.name}",
            int(result.optimization_status.value),
        )
