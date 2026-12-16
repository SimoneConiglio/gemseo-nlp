"""Settings of SciPy trust-constr."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic import PositiveFloat
from pydantic import PositiveInt

from gemseo_nlp.settings._base import BaseNLPSettings


class TRUST_CONSTR_Settings(BaseNLPSettings):  # noqa: N801
    """Settings of SciPy trust-constr."""

    _TARGET_CLASS_NAME = "TRUST_CONSTR"

    gtol: PositiveFloat = Field(default=1e-8, description="Lagrangian gradient tol.")
    xtol: PositiveFloat = Field(default=1e-10, description="Trust radius tolerance.")
    barrier_tol: PositiveFloat = Field(default=1e-8, description="Barrier tolerance.")
    max_solver_iter: PositiveInt = Field(default=100000, description="SciPy maxiter.")
    quasi_newton: Literal["BFGS", "SR1"] = Field(
        default="BFGS", description="Dense quasi-Newton Hessian approximation."
    )
    declare_linear_constraints: bool = Field(
        default=True,
        description="Pass MDOLinearFunction constraints as scipy LinearConstraint.",
    )
