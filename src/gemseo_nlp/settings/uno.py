"""Settings of the Uno algorithms (unopy) with an L-BFGS Hessian."""

from __future__ import annotations

from typing import Any

from pydantic import Field
from pydantic import PositiveFloat
from pydantic import PositiveInt

from gemseo_nlp.settings._base import BaseNLPSettings


class BaseUnoSettings(BaseNLPSettings):
    """Base settings of the Uno algorithms."""

    preset: str = Field(default="filtersqp", description="The Uno preset.")
    hessian_model: str = Field(
        default="LBFGS", description="Uno Hessian model (LBFGS, identity, zero)."
    )
    quasi_newton_memory_size: PositiveInt = Field(
        default=6, description="Number of L-BFGS correction pairs."
    )
    primal_tolerance: PositiveFloat = Field(
        default=1e-8, description="Uno primal (feasibility) tolerance."
    )
    dual_tolerance: PositiveFloat = Field(
        default=1e-8, description="Uno dual (stationarity) tolerance."
    )
    max_solver_iter: PositiveInt = Field(
        default=100000,
        description="Uno ``max_iterations`` (GEMSEO ``max_iter`` remains the budget).",
    )
    logger: str = Field(default="SILENT", description="Uno logger level.")
    uno_options: dict[str, Any] = Field(
        default_factory=dict, description="Extra Uno options passed verbatim."
    )


class UNO_FILTERSQP_Settings(BaseUnoSettings):  # noqa: N801
    """Uno with the ``filtersqp`` preset (trust-region filter SQP)."""

    _TARGET_CLASS_NAME = "UNO_FILTERSQP"
    preset: str = Field(default="filtersqp", description="The Uno preset.")


class UNO_FUNNELSQP_Settings(BaseUnoSettings):  # noqa: N801
    """Uno with the ``funnelsqp`` preset (funnel SQP)."""

    _TARGET_CLASS_NAME = "UNO_FUNNELSQP"
    preset: str = Field(default="funnelsqp", description="The Uno preset.")


class UNO_IPM_Settings(BaseUnoSettings):  # noqa: N801
    """Uno with the ``ipopt`` preset (filter line-search interior point)."""

    _TARGET_CLASS_NAME = "UNO_IPM"
    preset: str = Field(default="ipopt", description="The Uno preset.")
