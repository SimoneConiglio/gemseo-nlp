"""Scalable gradient-based NLP solvers for GEMSEO.

Libraries:
- ``CyIpoptLibrary``: IPOPT through the low-level ``cyipopt.Problem`` interface
  (stacked sparse constraint Jacobian, limited-memory Hessian, constant linear rows).
- ``UnoLibrary``: Uno (SQP / interior point) through ``unopy`` with an L-BFGS Hessian.
- ``TrustConstrLibrary``: SciPy ``trust-constr`` with linear constraints passed as
  ``scipy.optimize.LinearConstraint``.
"""

from __future__ import annotations
