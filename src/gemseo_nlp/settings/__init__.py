"""Settings of the gemseo-nlp algorithms."""

from __future__ import annotations

from gemseo_nlp.settings.ipopt import IPOPT_LM_Settings
from gemseo_nlp.settings.trust_constr import TRUST_CONSTR_Settings

__all__ = [
    "IPOPT_LM_Settings",
    "TRUST_CONSTR_Settings",
]
