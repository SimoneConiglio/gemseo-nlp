"""Settings of IPOPT with a limited-memory Hessian."""

from __future__ import annotations

from typing import Any
from typing import Literal

from pydantic import Field
from pydantic import NonNegativeInt
from pydantic import PositiveFloat
from pydantic import PositiveInt

from gemseo_nlp.settings._base import BaseNLPSettings


class IPOPT_LM_Settings(BaseNLPSettings):  # noqa: N801
    """Settings of IPOPT_LM (cyipopt low-level interface)."""

    _TARGET_CLASS_NAME = "IPOPT_LM"

    tol: PositiveFloat = Field(
        default=1e-8, description="IPOPT scaled NLP error tolerance (``tol``)."
    )
    acceptable_tol: PositiveFloat = Field(
        default=1e-6, description="IPOPT acceptable tolerance (``acceptable_tol``)."
    )
    constr_viol_tol: PositiveFloat = Field(
        default=1e-4, description="IPOPT absolute constraint violation tolerance."
    )
    max_solver_iter: PositiveInt = Field(
        default=100000,
        description="IPOPT ``max_iter`` (GEMSEO ``max_iter`` remains the budget).",
    )
    limited_memory_max_history: NonNegativeInt = Field(
        default=6, description="Number of L-BFGS correction pairs."
    )
    mu_strategy: Literal["monotone", "adaptive"] = Field(
        default="monotone", description="IPOPT barrier parameter update strategy."
    )
    linear_solver: str = Field(
        default="mumps", description="IPOPT sparse linear solver (mumps, ma27, ...)."
    )
    bound_relax_factor: float = Field(
        default=0.0,
        description="IPOPT bound relaxation; 0 keeps iterates inside the design "
        "space, which GEMSEO requires (IPOPT's own default is 1e-8).",
    )
    print_level: NonNegativeInt = Field(default=0, description="IPOPT verbosity.")
    declare_linear_constraints: bool = Field(
        default=True,
        description="Set ``jac_c_constant``/``jac_d_constant`` when all equality/"
        "inequality constraints are MDOLinearFunction instances.",
    )
    ipopt_options: dict[str, Any] = Field(
        default_factory=dict, description="Extra IPOPT options passed verbatim."
    )
