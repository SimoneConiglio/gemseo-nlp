"""Common settings: GEMSEO's own f/x tolerance criteria are disabled by default.

These solvers have a KKT-based termination test; GEMSEO's relative/absolute
tolerance criteria on successive iterates (``ftol_*``, ``xtol_*``) can stop them
early on a slow but still converging sequence (the L-BFGS-B issue observed in
gemseo-box-subdivision), so they are set to 0 here. They can still be set by the user.
"""

from __future__ import annotations

from gemseo.algos.opt.base_gradient_based_algorithm_settings import (
    BaseGradientBasedAlgorithmSettings,
)
from gemseo.algos.opt.base_optimizer_settings import BaseOptimizerSettings
from pydantic import Field
from pydantic import NonNegativeFloat


class BaseNLPSettings(BaseOptimizerSettings, BaseGradientBasedAlgorithmSettings):
    """Base settings of the gemseo-nlp algorithms."""

    eq_tolerance: NonNegativeFloat = Field(
        default=1e-6,
        description="Tolerance on equality constraints used by GEMSEO to judge "
        "feasibility (GEMSEO's generic default is 1e-2; SciPy algorithms use 1e-6).",
    )

    ftol_rel: NonNegativeFloat = Field(
        default=0.0, description="GEMSEO relative tolerance on the objective (0: off)."
    )
    ftol_abs: NonNegativeFloat = Field(
        default=0.0, description="GEMSEO absolute tolerance on the objective (0: off)."
    )
    xtol_rel: NonNegativeFloat = Field(
        default=0.0, description="GEMSEO relative tolerance on the design (0: off)."
    )
    xtol_abs: NonNegativeFloat = Field(
        default=0.0, description="GEMSEO absolute tolerance on the design (0: off)."
    )
