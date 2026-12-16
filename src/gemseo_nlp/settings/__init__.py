"""Settings of the gemseo-nlp algorithms."""

from __future__ import annotations

from gemseo_nlp.settings.ipopt import IPOPT_LM_Settings
from gemseo_nlp.settings.trust_constr import TRUST_CONSTR_Settings
from gemseo_nlp.settings.uno import UNO_FILTERSQP_Settings
from gemseo_nlp.settings.uno import UNO_FUNNELSQP_Settings
from gemseo_nlp.settings.uno import UNO_IPM_Settings

__all__ = [
    "IPOPT_LM_Settings",
    "TRUST_CONSTR_Settings",
    "UNO_FILTERSQP_Settings",
    "UNO_FUNNELSQP_Settings",
    "UNO_IPM_Settings",
]
