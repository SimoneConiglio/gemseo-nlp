"""Constrained NLP benchmark problems as GEMSEO OptimizationProblem instances.

Each problem is a :class:`Spec` (pure numpy functions and analytic derivatives) that
is turned into a GEMSEO problem by :func:`to_gemseo`. User-level calls are counted
(objective value, objective gradient, nonlinear constraint values, nonlinear
constraint Jacobians), so that the cost reflects what a real (adjoint) simulation
would pay, independently of GEMSEO's database caching.

Contents
- Hock-Schittkowski problems (Hock & Schittkowski 1981, Lecture Notes in Economics and
  Mathematical Systems 187), coded by hand with their published optima.
- GEMSEO problems: Power2, Rosenbrock (bound-constrained).
- Scalable families with independent n and m:
  * ``chained_rosenbrock_trigexp(n, m)``: chained Rosenbrock objective with the
    first m of the n-2 "trig-exp" equality constraints of Luksan & Vlcek (1999),
    "Sparse and partially separable test problems for unconstrained and equality
    constrained optimization" (problem with chained trig-exp constraints).
  * ``sparse_qc(n, m_eq, m_ineq, m_lin)``: convex coupled quadratic objective,
    nonlinear equality and convex inequality constraints and linear inequality
    constraints, each coupling 5 random variables (sparse Jacobian), feasible by
    construction.
  * ``bounded_rosenbrock(n)``: generalized Rosenbrock in [-2, 2]^n (bound-only).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from dataclasses import field
from typing import Callable

import numpy as np
from gemseo.algos.design_space import DesignSpace
from gemseo.algos.optimization_problem import OptimizationProblem
from gemseo.core.mdo_functions.mdo_function import MDOFunction
from gemseo.core.mdo_functions.mdo_linear_function import MDOLinearFunction
from scipy.sparse import csr_array


@dataclass
class Con:
    """A constraint ``fun(x) = 0`` (eq) or ``fun(x) <= 0`` (ineq)."""

    name: str
    kind: str  # "eq" | "ineq"
    fun: Callable
    jac: Callable
    linear: bool = False
    matrix: np.ndarray | None = None  # A in fun(x) = A x + b when linear
    offset: np.ndarray | None = None  # b


@dataclass
class Spec:
    name: str
    n: int
    f: Callable
    g: Callable
    x0: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    cons: list[Con] = field(default_factory=list)
    f_opt: float | None = None
    family: str = "HS"

    @property
    def m(self) -> int:
        return sum(np.atleast_1d(c.fun(self.x0)).size for c in self.cons)

    @property
    def m_lin(self) -> int:
        return sum(np.atleast_1d(c.fun(self.x0)).size for c in self.cons if c.linear)


def lin(name, kind, a, b):
    """Linear constraint ``a x + b`` (``a`` 2D)."""
    a = np.atleast_2d(np.asarray(a, float))
    b = np.atleast_1d(np.asarray(b, float))
    return Con(name, kind, lambda x: a @ x + b, lambda x: a.copy(), True, a, b)


def nl(name, kind, fun, jac):
    return Con(name, kind, lambda x: np.atleast_1d(fun(x)), lambda x: np.atleast_2d(jac(x)))


INF = np.inf


def _box(n, lo=-INF, hi=INF):
    return np.full(n, float(lo)), np.full(n, float(hi))


# --------------------------------------------------------------------- HS set
def hs006():
    lb, ub = _box(2)
    return Spec("HS006", 2, lambda x: (1 - x[0]) ** 2, lambda x: np.array([-2 * (1 - x[0]), 0.0]),
                np.array([-1.2, 1.0]), lb, ub,
                [nl("c", "eq", lambda x: 10 * (x[1] - x[0] ** 2), lambda x: [-20 * x[0], 10.0])], 0.0)


def hs007():
    lb, ub = _box(2)
    return Spec("HS007", 2, lambda x: np.log(1 + x[0] ** 2) - x[1],
                lambda x: np.array([2 * x[0] / (1 + x[0] ** 2), -1.0]), np.array([2.0, 2.0]), lb, ub,
                [nl("c", "eq", lambda x: (1 + x[0] ** 2) ** 2 + x[1] ** 2 - 4,
                    lambda x: [4 * x[0] * (1 + x[0] ** 2), 2 * x[1]])], -np.sqrt(3))


def hs010():
    lb, ub = _box(2)
    return Spec("HS010", 2, lambda x: x[0] - x[1], lambda x: np.array([1.0, -1.0]),
                np.array([-10.0, 10.0]), lb, ub,
                [nl("c", "ineq", lambda x: -(-3 * x[0] ** 2 + 2 * x[0] * x[1] - x[1] ** 2 + 1),
                    lambda x: [6 * x[0] - 2 * x[1], -2 * x[0] + 2 * x[1]])], -1.0)


def hs011():
    lb, ub = _box(2)
    return Spec("HS011", 2, lambda x: (x[0] - 5) ** 2 + x[1] ** 2 - 25,
                lambda x: np.array([2 * (x[0] - 5), 2 * x[1]]), np.array([4.9, 0.1]), lb, ub,
                [nl("c", "ineq", lambda x: x[0] ** 2 - x[1], lambda x: [2 * x[0], -1.0])],
                -8.498464223)


def hs014():
    lb, ub = _box(2)
    return Spec("HS014", 2, lambda x: (x[0] - 2) ** 2 + (x[1] - 1) ** 2,
                lambda x: np.array([2 * (x[0] - 2), 2 * (x[1] - 1)]), np.array([2.0, 2.0]), lb, ub,
                [lin("l", "eq", [[1.0, -2.0]], [1.0]),
                 nl("c", "ineq", lambda x: x[0] ** 2 / 4 + x[1] ** 2 - 1, lambda x: [x[0] / 2, 2 * x[1]])],
                9 - 2.875 * np.sqrt(7))


def hs021():
    lb, ub = np.array([2.0, -50.0]), np.array([50.0, 50.0])
    return Spec("HS021", 2, lambda x: 0.01 * x[0] ** 2 + x[1] ** 2 - 100,
                lambda x: np.array([0.02 * x[0], 2 * x[1]]), np.array([2.0, -1.0]), lb, ub,
                [lin("l", "ineq", [[-10.0, 1.0]], [10.0])], -99.96)


def hs028():
    lb, ub = _box(3)
    return Spec("HS028", 3, lambda x: (x[0] + x[1]) ** 2 + (x[1] + x[2]) ** 2,
                lambda x: np.array([2 * (x[0] + x[1]), 2 * (x[0] + x[1]) + 2 * (x[1] + x[2]), 2 * (x[1] + x[2])]),
                np.array([-4.0, 1.0, 1.0]), lb, ub, [lin("l", "eq", [[1.0, 2.0, 3.0]], [-1.0])], 0.0)


def hs035():
    lb, ub = _box(3, 0.0)
    f = lambda x: 9 - 8 * x[0] - 6 * x[1] - 4 * x[2] + 2 * x[0] ** 2 + 2 * x[1] ** 2 + x[2] ** 2 + 2 * x[0] * x[1] + 2 * x[0] * x[2]
    g = lambda x: np.array([-8 + 4 * x[0] + 2 * x[1] + 2 * x[2], -6 + 4 * x[1] + 2 * x[0], -4 + 2 * x[2] + 2 * x[0]])
    return Spec("HS035", 3, f, g, np.full(3, 0.5), lb, ub,
                [lin("l", "ineq", [[1.0, 1.0, 2.0]], [-3.0])], 1 / 9)


def hs040():
    lb, ub = _box(4)
    f = lambda x: -x[0] * x[1] * x[2] * x[3]
    g = lambda x: -np.array([x[1] * x[2] * x[3], x[0] * x[2] * x[3], x[0] * x[1] * x[3], x[0] * x[1] * x[2]])
    c = lambda x: np.array([x[0] ** 3 + x[1] ** 2 - 1, x[0] ** 2 * x[3] - x[2], x[3] ** 2 - x[1]])
    j = lambda x: np.array([[3 * x[0] ** 2, 2 * x[1], 0, 0], [2 * x[0] * x[3], 0, -1, x[0] ** 2], [0, -1, 0, 2 * x[3]]])
    return Spec("HS040", 4, f, g, np.full(4, 0.8), lb, ub, [nl("c", "eq", c, j)], -0.25)


def hs043():
    lb, ub = _box(4)
    f = lambda x: x[0] ** 2 + x[1] ** 2 + 2 * x[2] ** 2 + x[3] ** 2 - 5 * x[0] - 5 * x[1] - 21 * x[2] + 7 * x[3]
    g = lambda x: np.array([2 * x[0] - 5, 2 * x[1] - 5, 4 * x[2] - 21, 2 * x[3] + 7])
    c = lambda x: -np.array([
        8 - x[0] ** 2 - x[1] ** 2 - x[2] ** 2 - x[3] ** 2 - x[0] + x[1] - x[2] + x[3],
        10 - x[0] ** 2 - 2 * x[1] ** 2 - x[2] ** 2 - 2 * x[3] ** 2 + x[0] + x[3],
        5 - 2 * x[0] ** 2 - x[1] ** 2 - x[2] ** 2 - 2 * x[0] + x[1] + x[3]])
    j = lambda x: -np.array([
        [-2 * x[0] - 1, -2 * x[1] + 1, -2 * x[2] - 1, -2 * x[3] + 1],
        [-2 * x[0] + 1, -4 * x[1], -2 * x[2], -4 * x[3] + 1],
        [-4 * x[0] - 2, -2 * x[1] + 1, -2 * x[2], 1.0]])
    return Spec("HS043", 4, f, g, np.zeros(4), lb, ub, [nl("c", "ineq", c, j)], -44.0)


def hs048():
    lb, ub = _box(5)
    f = lambda x: (x[0] - 1) ** 2 + (x[1] - x[2]) ** 2 + (x[3] - x[4]) ** 2
    g = lambda x: np.array([2 * (x[0] - 1), 2 * (x[1] - x[2]), -2 * (x[1] - x[2]), 2 * (x[3] - x[4]), -2 * (x[3] - x[4])])
    return Spec("HS048", 5, f, g, np.array([3.0, 5, -3, 2, -2]), lb, ub,
                [lin("l", "eq", [[1.0, 1, 1, 1, 1], [0, 0, 1, -2, -2]], [-5.0, 3.0])], 0.0)


def hs065():
    lb, ub = np.array([-4.5, -4.5, -5.0]), np.array([4.5, 4.5, 5.0])
    f = lambda x: (x[0] - x[1]) ** 2 + (x[0] + x[1] - 10) ** 2 / 9 + (x[2] - 5) ** 2
    g = lambda x: np.array([2 * (x[0] - x[1]) + 2 * (x[0] + x[1] - 10) / 9,
                            -2 * (x[0] - x[1]) + 2 * (x[0] + x[1] - 10) / 9, 2 * (x[2] - 5)])
    return Spec("HS065", 3, f, g, np.array([-4.5, 4.5, 0.0]), lb, ub,
                [nl("c", "ineq", lambda x: x @ x - 48, lambda x: 2 * x)], 0.9535288567)


def hs071():
    lb, ub = _box(4, 1.0, 5.0)
    f = lambda x: x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]
    g = lambda x: np.array([x[0] * x[3] + x[3] * (x[0] + x[1] + x[2]), x[0] * x[3], x[0] * x[3] + 1, x[0] * (x[0] + x[1] + x[2])])
    return Spec("HS071", 4, f, g, np.array([1.0, 5, 5, 1]), lb, ub, [
        nl("c1", "ineq", lambda x: 25 - np.prod(x), lambda x: -np.array([np.prod(x) / xi for xi in x])),
        nl("c2", "eq", lambda x: x @ x - 40, lambda x: 2 * x)], 17.0140173)


def hs076():
    lb, ub = _box(4, 0.0)
    f = lambda x: x[0] ** 2 + 0.5 * x[1] ** 2 + x[2] ** 2 + 0.5 * x[3] ** 2 - x[0] * x[2] + x[2] * x[3] - x[0] - 3 * x[1] + x[2] - x[3]
    g = lambda x: np.array([2 * x[0] - x[2] - 1, x[1] - 3, 2 * x[2] - x[0] + x[3] + 1, x[3] + x[2] - 1])
    return Spec("HS076", 4, f, g, np.full(4, 0.5), lb, ub, [
        lin("l", "ineq", [[1.0, 2, 1, 1], [3, 1, 2, -1], [0, -1, -4, 0]], [-5.0, -4.0, 1.5])], -4.681818181)


HS_PROBLEMS = [hs006, hs007, hs010, hs011, hs014, hs021, hs028, hs035, hs040, hs043, hs048, hs065, hs071, hs076]


# ------------------------------------------------------------- GEMSEO problems
def power2():
    lb, ub = _box(3, -1.0, 1.0)
    return Spec("Power2", 3, lambda x: float(np.sum(x ** 2)), lambda x: 2 * x, np.ones(3), lb, ub, [
        nl("ineq1", "ineq", lambda x: 0.5 - x[0] ** 3, lambda x: [-3 * x[0] ** 2, 0, 0]),
        nl("ineq2", "ineq", lambda x: 0.5 - x[1] ** 3, lambda x: [0, -3 * x[1] ** 2, 0]),
        nl("eq", "eq", lambda x: 0.9 - x[2] ** 3, lambda x: [0, 0, -3 * x[2] ** 2])],
        2 * 0.5 ** (2 / 3) + 0.9 ** (2 / 3), family="GEMSEO")


def _rosen(x):
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def _rosen_grad(x):
    g = np.zeros_like(x)
    d = x[1:] - x[:-1] ** 2
    g[:-1] += -400 * x[:-1] * d - 2 * (1 - x[:-1])
    g[1:] += 200 * d
    return g


def bounded_rosenbrock(n, seed=0):
    rng = np.random.default_rng(seed)
    lb, ub = _box(n, -2.0, 2.0)
    return Spec(f"BoundRosen_n{n}", n, _rosen, _rosen_grad, rng.uniform(-2, 2, n), lb, ub, [], 0.0,
                family="bound")


# ----------------------------------------------------------- scalable families
def chained_rosenbrock_trigexp(n, m=None, seed=None):
    """Chained Rosenbrock + first m trig-exp equality constraints (m <= n-2)."""
    m = n - 2 if m is None else m
    lb, ub = _box(n)
    x0 = np.where(np.arange(n) % 2 == 0, -1.2, 1.0) if seed is None else \
        np.random.default_rng(seed).uniform(-1.5, 1.5, n)
    k = np.arange(m)

    def c(x):
        a, b, d = x[k], x[k + 1], x[k + 2]
        return (3 * b ** 3 + 2 * d - 5 + np.sin(b - d) * np.sin(b + d) + 4 * b
                - a * np.exp(a - b) - 3)

    def jac_sparse(x):
        a, b, d = x[k], x[k + 1], x[k + 2]
        e = np.exp(a - b)
        da = -e - a * e
        db = 9 * b ** 2 + np.cos(b - d) * np.sin(b + d) + np.sin(b - d) * np.cos(b + d) + 4 + a * e
        dd = 2 - np.cos(b - d) * np.sin(b + d) + np.sin(b - d) * np.cos(b + d)
        rows = np.concatenate([k, k, k])
        cols = np.concatenate([k, k + 1, k + 2])
        return csr_array((np.concatenate([da, db, dd]), (rows, cols)), shape=(m, n))

    con = Con("trigexp", "eq", c, jac_sparse)
    con.sparse = True
    return Spec(f"CRosenTrigExp_n{n}_m{m}", n, _rosen, _rosen_grad, x0, lb, ub, [con] if m else [],
                None, family="chained")


def sparse_qc(n, m_eq=0, m_ineq=0, m_lin=0, seed=0, k=5):
    """Feasible-by-construction sparse problem with independent constraint counts."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(-2, 2, n)
    x_feas = rng.uniform(-0.5, 0.5, n)
    lb, ub = _box(n, -3.0, 3.0)

    def f(x):
        return float(np.sum((x - t) ** 2) + 0.5 * np.sum((x[1:] - x[:-1]) ** 2))

    def g(x):
        gr = 2 * (x - t)
        d = x[1:] - x[:-1]
        gr[1:] += d
        gr[:-1] -= d
        return gr

    cons = []

    def supports(m):
        return np.array([rng.choice(n, size=min(k, n), replace=False) for _ in range(m)]).reshape(m, -1)

    if m_eq:
        s_eq = supports(m_eq)
        w_eq = rng.uniform(0.5, 1.5, s_eq.shape)
        h = lambda x: np.sum(w_eq * (x[s_eq] + 0.1 * x[s_eq] ** 3), axis=1)
        rhs_eq = h(x_feas)

        def jh(x):
            vals = w_eq * (1 + 0.3 * x[s_eq] ** 2)
            rows = np.repeat(np.arange(m_eq), s_eq.shape[1])
            return csr_array((vals.ravel(), (rows, s_eq.ravel())), shape=(m_eq, n))

        con = Con("h", "eq", lambda x: h(x) - rhs_eq, jh)
        con.sparse = True
        cons.append(con)
    if m_ineq:
        s_in = supports(m_ineq)
        q = lambda x: np.sum(x[s_in] ** 2, axis=1)
        r = q(x_feas) + 0.05

        def jq(x):
            rows = np.repeat(np.arange(m_ineq), s_in.shape[1])
            return csr_array(((2 * x[s_in]).ravel(), (rows, s_in.ravel())), shape=(m_ineq, n))

        con = Con("q", "ineq", lambda x: q(x) - r, jq)
        con.sparse = True
        cons.append(con)
    if m_lin:
        s_l = supports(m_lin)
        a = np.zeros((m_lin, n))
        for i, s in enumerate(s_l):
            a[i, s] = rng.normal(size=s.size)
        b = -(a @ x_feas) - 0.05
        cons.append(lin("l", "ineq", a, b))
    x0 = rng.uniform(-1, 1, n)
    return Spec(f"SparseQC_n{n}_e{m_eq}_i{m_ineq}_l{m_lin}", n, f, g, x0, lb, ub, cons, None,
                family="sparse_qc")


# ------------------------------------------------------------------ to GEMSEO
def make_spec(key: str) -> Spec:
    """Problem keys: 'HS071', 'Power2', 'chained:n:m', 'sqc:n:e:i:l:seed', 'brosen:n:seed'."""
    parts = key.split(":")
    if parts[0] == "chained":
        return chained_rosenbrock_trigexp(int(parts[1]), int(parts[2]))
    if parts[0] == "sqc":
        n, e, i, l, s = map(int, parts[1:])
        return sparse_qc(n, e, i, l, seed=s)
    if parts[0] == "brosen":
        return bounded_rosenbrock(int(parts[1]), int(parts[2]))
    if key == "Power2":
        return power2()
    return globals()[key.lower()]()


_SPECS: dict[str, Spec] = {}


class _Call:
    """Picklable callable (for gemseo-benchmark): rebuilds the spec from its key."""

    def __init__(self, key, what, index=None, counters=None, sparse=False):
        self.key, self.what, self.index, self.counters, self.sparse = key, what, index, counters, sparse

    def __call__(self, x):
        spec = _SPECS.get(self.key)
        if spec is None:
            spec = _SPECS[self.key] = make_spec(self.key)
        if self.counters is not None:
            self.counters[self.what] += 1
        if self.what == "f":
            return np.atleast_1d(spec.f(x))[0]
        if self.what == "g":
            return spec.g(x)
        con = spec.cons[self.index]
        if self.what == "c":
            return np.atleast_1d(con.fun(x))
        jac = con.jac(x)
        if hasattr(jac, "tocsr"):
            return jac if self.sparse else jac.toarray()
        return np.atleast_2d(jac)


def to_gemseo_picklable(key: str, declare_linear=True, x0=None):
    """Same as :func:`to_gemseo` but with picklable functions (no counters)."""
    spec = make_spec(key)
    ds = DesignSpace()
    ds.add_variable("x", spec.n, lower_bound=np.asarray(spec.lb, float),
                    upper_bound=np.asarray(spec.ub, float),
                    value=np.array(spec.x0 if x0 is None else x0, float))
    problem = OptimizationProblem(ds)
    problem.objective = MDOFunction(_Call(key, "f"), "f", jac=_Call(key, "g"))
    for i, con in enumerate(spec.cons):
        if con.linear and declare_linear:
            fun = MDOLinearFunction(con.matrix, con.name, value_at_zero=con.offset)
        else:
            fun = MDOFunction(_Call(key, "c", i), con.name, jac=_Call(key, "cj", i))
        problem.add_constraint(fun, constraint_type=con.kind)
    return problem


def to_gemseo(spec: Spec, declare_linear=True, sparse=False, x0=None, counters=None):
    """Build a GEMSEO OptimizationProblem; return (problem, counters)."""
    counters = Counter() if counters is None else counters
    ds = DesignSpace()
    lb, ub = np.asarray(spec.lb, float), np.asarray(spec.ub, float)
    x0 = spec.x0 if x0 is None else x0
    ds.add_variable("x", spec.n, lower_bound=lb, upper_bound=ub, value=np.array(x0, float))
    problem = OptimizationProblem(ds)

    def f(x):
        counters["f"] += 1
        return np.atleast_1d(spec.f(x))[0]

    def g(x):
        counters["g"] += 1
        return spec.g(x)

    problem.objective = MDOFunction(f, "f", jac=g)
    for con in spec.cons:
        if con.linear and declare_linear:
            fun = MDOLinearFunction(con.matrix, con.name, value_at_zero=con.offset)
        else:
            def cfun(x, con=con):
                counters["c"] += 1
                return np.atleast_1d(con.fun(x))

            def cjac(x, con=con):
                counters["cj"] += 1
                jac = con.jac(x)
                if getattr(con, "sparse", False) and not sparse:
                    return jac.toarray()
                return np.atleast_2d(jac) if not hasattr(jac, "tocsr") else jac

            fun = MDOFunction(cfun, con.name, jac=cjac)
        problem.add_constraint(fun, constraint_type=con.kind)
    problem.counters = counters
    return problem, counters
