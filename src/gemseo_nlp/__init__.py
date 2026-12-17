"""Scalable gradient-based NLP solvers for GEMSEO.

Libraries:
- ``CyIpoptLibrary``: IPOPT through the low-level ``cyipopt.Problem`` interface
  (stacked sparse constraint Jacobian, limited-memory Hessian, constant linear rows).
- ``TrustConstrLibrary``: SciPy ``trust-constr`` with linear constraints passed as
  ``scipy.optimize.LinearConstraint``.

For Uno, use the GEMSEO plugin shipped with Uno itself (``unopy.gemseo``).
"""

from __future__ import annotations
