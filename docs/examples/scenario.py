"""Use gemseo-nlp algorithms in an MDO scenario (Sellar problem, MDF formulation).

Run: python docs/examples/scenario.py
"""

from __future__ import annotations

from gemseo import create_scenario
from gemseo.problems.mdo.sellar.sellar_1 import Sellar1
from gemseo.problems.mdo.sellar.sellar_2 import Sellar2
from gemseo.problems.mdo.sellar.sellar_design_space import SellarDesignSpace
from gemseo.problems.mdo.sellar.sellar_system import SellarSystem

from gemseo_nlp.settings import UNO_FILTERSQP_Settings

if __name__ == "__main__":
    disciplines = [Sellar1(), Sellar2(), SellarSystem()]
    scenario = create_scenario(
        disciplines, "obj", SellarDesignSpace(), formulation_name="MDF"
    )
    scenario.add_constraint("c_1", constraint_type="ineq")
    scenario.add_constraint("c_2", constraint_type="ineq")

    # Either an algorithm name with keyword settings ...
    scenario.execute(algo_name="IPOPT_LM", max_iter=100)
    print("IPOPT_LM objective:", scenario.optimization_result.f_opt)

    # ... or a settings model.
    scenario = create_scenario(
        [Sellar1(), Sellar2(), SellarSystem()], "obj", SellarDesignSpace(),
        formulation_name="MDF",
    )
    scenario.add_constraint("c_1", constraint_type="ineq")
    scenario.add_constraint("c_2", constraint_type="ineq")
    scenario.execute(UNO_FILTERSQP_Settings(max_iter=100))
    print("UNO_FILTERSQP objective:", scenario.optimization_result.f_opt)
