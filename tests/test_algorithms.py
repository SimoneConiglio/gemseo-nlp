"""Tests of the gemseo-nlp algorithms on problems with known optima."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from gemseo import execute_algo
from gemseo.algos.design_space_utils import get_value_and_bounds
from gemseo.algos.opt.factory import OptimizationLibraryFactory

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from nlpbench import problems as P  # noqa: E402

from gemseo_nlp._stacked_nlp import StackedNLP  # noqa: E402

ALGOS = ["IPOPT_LM", "UNO_FILTERSQP", "UNO_FUNNELSQP", "UNO_IPM", "TRUST_CONSTR"]

# Python module each algorithm needs; tests of an algorithm whose backend is not
# installed are skipped, unless GEMSEO_NLP_REQUIRE_ALL_BACKENDS=1 (set in the Linux
# CI jobs that install every backend), in which case they fail.
_BACKEND = {"IPOPT_LM": "cyipopt", "UNO_FILTERSQP": "unopy", "UNO_FUNNELSQP": "unopy",
            "UNO_IPM": "unopy", "TRUST_CONSTR": "scipy"}


def _has_module(name: str) -> bool:
    import importlib.util

    if name == "cyipopt":
        from gemseo_nlp.ipopt import import_cyipopt

        try:
            import_cyipopt()
        except ImportError:
            return False
        return True
    return importlib.util.find_spec(name) is not None


@pytest.fixture(autouse=True)
def _skip_missing_backend(request):
    callspec = getattr(request.node, "callspec", None)
    algo = callspec.params.get("algo") if callspec else None
    if algo and not _has_module(_BACKEND[algo]):
        if os.environ.get("GEMSEO_NLP_REQUIRE_ALL_BACKENDS") == "1":
            pytest.fail(f"{_BACKEND[algo]} is required for {algo} but not installed")
        pytest.skip(f"{_BACKEND[algo]} not installed")
PROBLEMS = [P.hs006, P.hs007, P.hs014, P.hs021, P.hs028, P.hs035, P.hs040, P.hs043,
            P.hs048, P.hs065, P.hs071, P.hs076, P.power2]
# TRUST_CONSTR is a barrier method with looser default accuracy.
TOL = {"TRUST_CONSTR": 1e-3}


def _solve(spec, algo, declare_linear=True, sparse=False, **settings):
    problem, counters = P.to_gemseo(spec, declare_linear=declare_linear, sparse=sparse)
    result = execute_algo(problem, algo_name=algo, max_iter=settings.pop("max_iter", 500),
                          **settings)
    return problem, result, counters


def test_algorithms_are_registered():
    algorithms = OptimizationLibraryFactory().algorithms
    for algo in ALGOS:
        assert algo in algorithms


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("make", PROBLEMS, ids=lambda f: f.__name__)
def test_known_optimum(algo, make):
    spec = make()
    _, result, _ = _solve(spec, algo)
    tol = TOL.get(algo, 1e-5)
    assert result.is_feasible
    assert result.f_opt == pytest.approx(spec.f_opt, abs=tol * (1 + abs(spec.f_opt)))


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("make", [P.hs014, P.hs035, P.hs048, P.hs076], ids=lambda f: f.__name__)
def test_linear_vs_nonlinear_declaration(algo, make):
    """Declaring a linear constraint as linear or not must give the same optimum,
    and when declared linear its Jacobian must never be evaluated by the user code."""
    spec = make()
    _, res_lin, cnt_lin = _solve(spec, algo, declare_linear=True)
    _, res_nl, cnt_nl = _solve(spec, algo, declare_linear=False)
    tol = TOL.get(algo, 1e-5)
    assert res_lin.f_opt == pytest.approx(res_nl.f_opt, abs=tol * (1 + abs(spec.f_opt)))
    if all(c.linear for c in spec.cons):
        assert cnt_lin["cj"] == 0
        assert cnt_nl["cj"] > 0


def test_stacked_nlp_ordering_and_flags():
    spec = P.hs014()  # one linear equality, one nonlinear inequality
    problem, _ = P.to_gemseo(spec)
    problem.preprocess_functions(is_function_input_normalized=False)
    x_0, _, _ = get_value_and_bounds(problem.design_space, False)
    nlp = StackedNLP(problem, x_0)
    assert nlp.blocks[0].is_linear and nlp.blocks[0].is_equality
    assert not nlp.blocks[1].is_linear
    assert nlp.equality_jacobian_is_constant
    assert not nlp.inequality_jacobian_is_constant
    assert nlp.n_linear_rows == 1
    np.testing.assert_allclose(nlp.lower, [0.0, -np.inf])
    np.testing.assert_allclose(nlp.upper, [0.0, 0.0])
    np.testing.assert_allclose(nlp.jacobian_matrix(x_0).toarray(),
                               [[1.0, -2.0], [x_0[0] / 2, 2 * x_0[1]]])


@pytest.mark.parametrize("algo", ["IPOPT_LM", "UNO_FILTERSQP", "UNO_IPM"])
def test_sparse_jacobian_matches_dense(algo):
    spec = P.chained_rosenbrock_trigexp(30, 20)
    _, res_d, _ = _solve(spec, algo, sparse=False, max_iter=2000)
    problem, res_s, _ = _solve(spec, algo, sparse=True, max_iter=2000)
    assert res_s.is_feasible
    assert res_s.f_opt == pytest.approx(res_d.f_opt, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("algo", ALGOS)
def test_max_iter_is_respected(algo):
    spec = P.chained_rosenbrock_trigexp(20, 10)
    problem, result, _ = _solve(spec, algo, max_iter=5)
    assert len(problem.database) <= 6
    assert "Maximum number of iterations" in str(result.message) or result.n_obj_call <= 6


@pytest.mark.parametrize("algo", ALGOS)
def test_bound_only_problem(algo):
    spec = P.bounded_rosenbrock(5, seed=1)  # seed 0 leads to the known local min f~3.93
    _, result, _ = _solve(spec, algo, max_iter=3000)
    assert result.f_opt < 1e-6 if algo != "TRUST_CONSTR" else result.f_opt < 1e-3
