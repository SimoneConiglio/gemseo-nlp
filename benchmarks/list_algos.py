"""List GEMSEO optimization algorithms and their declared capabilities."""
from gemseo.algos.opt.factory import OptimizationLibraryFactory
f = OptimizationLibraryFactory()
print(f"{'algo':38s} {'library':30s} grad  eq   ineq lin_only")
for name in sorted(f.algorithms):
    lib = f.create(name); d = lib.ALGORITHM_INFOS[name]
    print(f"{name:38s} {lib.__class__.__name__:30s} {str(d.require_gradient):5s} {str(d.handle_equality_constraints):5s}"
          f"{str(d.handle_inequality_constraints):5s} {getattr(d,'for_linear_problems','')}")
