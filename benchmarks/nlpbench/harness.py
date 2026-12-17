"""Run (problem instance, algorithm configuration, starting point) and measure.

Every run records, from user-level counters (independent of GEMSEO caching):
objective values ``f``, objective gradients ``g``, nonlinear constraint values ``c``
and nonlinear constraint Jacobians ``cj``; the wall time; and every point at which
the objective was evaluated. The quality is measured on these points with the pure
numpy problem functions (no counting): best objective among the points whose
constraint violation (including bounds) is <= FEAS_TOL, the violation and a KKT
residual at that point.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.optimize import lsq_linear  # noqa: E402
from scipy.sparse import csr_array  # noqa: E402
from scipy.sparse import issparse  # noqa: E402
from scipy.sparse import vstack  # noqa: E402

from nlpbench import problems as P  # noqa: E402

FEAS_TOL = 1e-6
logging.disable(logging.WARNING)

# --------------------------------------------------------------- algorithms
ALGORITHMS = {
    "SLSQP": dict(algo_name="SLSQP"),
    "NLOPT_SLSQP": dict(algo_name="NLOPT_SLSQP"),
    "AL1+L-BFGS-B": dict(algo_name="Augmented_Lagrangian_order_1",
                         sub_algorithm_name="L-BFGS-B",
                         sub_algorithm_settings={"max_iter": 2000}),
    "IPOPT_LM": dict(algo_name="IPOPT_LM"),
    # Exploratory Uno wrapper, run for the report (branch spike-2026-12); no longer in
    # gemseo-nlp: Uno ships its own GEMSEO plugin (unopy.gemseo).
    "UNO_FILTERSQP": dict(algo_name="UNO_FILTERSQP"),
    "UNO_FUNNELSQP": dict(algo_name="UNO_FUNNELSQP"),
    "UNO_IPM": dict(algo_name="UNO_IPM"),
    "TRUST_CONSTR": dict(algo_name="TRUST_CONSTR"),
    "L-BFGS-B": dict(algo_name="L-BFGS-B"),
    "TNC": dict(algo_name="TNC"),
    # L-BFGS-B with GEMSEO's f/x tolerance criteria off (gtol only), to separate
    # the algorithm from GEMSEO's default stopping criteria.
    "L-BFGS-B(tight)": dict(algo_name="L-BFGS-B", ftol_rel=0.0, ftol_abs=0.0,
                            xtol_rel=0.0, xtol_abs=0.0, gtol=1e-8),
}
SPARSE_OK = {"IPOPT_LM", "UNO_FILTERSQP", "UNO_FUNNELSQP", "UNO_IPM", "TRUST_CONSTR"}


# ----------------------------------------------------------------- problems
def make_spec(key: str) -> P.Spec:  # kept for compatibility
    return P.make_spec(key)


def _unused_make_spec(key: str) -> P.Spec:
    """Problem keys: 'HS071', 'Power2', 'chained:n:m', 'sqc:n:e:i:l:seed', 'brosen:n:seed'."""
    parts = key.split(":")
    if parts[0] == "chained":
        return P.chained_rosenbrock_trigexp(int(parts[1]), int(parts[2]))
    if parts[0] == "sqc":
        n, e, i, l, s = map(int, parts[1:])
        return P.sparse_qc(n, e, i, l, seed=s)
    if parts[0] == "brosen":
        return P.bounded_rosenbrock(int(parts[1]), int(parts[2]))
    if key == "Power2":
        return P.power2()
    return getattr(P, key.lower())()


def starting_point(spec: P.Spec, seed: int) -> np.ndarray:
    """Seed 0: the problem's standard x0; otherwise a perturbation kept in bounds."""
    if seed == 0:
        return spec.x0.copy()
    rng = np.random.default_rng(1000 + seed)
    scale = np.maximum(1.0, np.abs(spec.x0))
    x = spec.x0 + rng.uniform(-0.5, 0.5, spec.n) * scale
    lo = np.where(np.isfinite(spec.lb), spec.lb, -np.inf)
    hi = np.where(np.isfinite(spec.ub), spec.ub, np.inf)
    return np.clip(x, lo, hi)


# ------------------------------------------------------------------ quality
def _cons(spec, x):
    vals, jacs, kinds = [], [], []
    for con in spec.cons:
        v = np.atleast_1d(con.fun(x))
        j = con.jac(x)
        j = csr_array(j) if issparse(j) else csr_array(np.atleast_2d(np.asarray(j, float)))
        vals.append(v)
        jacs.append(j)
        kinds += [con.kind] * v.size
    if not vals:
        return np.zeros(0), csr_array((0, spec.n)), np.array([], dtype=object)
    return np.concatenate(vals), vstack(jacs).tocsr(), np.array(kinds)


def violation(spec, x) -> float:
    v, _, kinds = _cons(spec, x)
    viol = 0.0
    if v.size:
        eq = kinds == "eq"
        viol = max(np.max(np.abs(v[eq]), initial=0.0), np.max(np.maximum(v[~eq], 0), initial=0.0))
    viol = max(viol, np.max(np.maximum(spec.lb - x, 0), initial=0.0),
               np.max(np.maximum(x - spec.ub, 0), initial=0.0))
    return float(viol)


def kkt_residual(spec, x, act_tol=1e-6) -> float:
    """Relative stationarity residual min ||grad f + J_A^T lam||_inf / max(1,||grad f||_inf),
    with lam >= 0 for active inequalities and bound multipliers of the right sign."""
    grad = np.asarray(spec.g(x), float)
    v, jac, kinds = _cons(spec, x)
    rows, lo, hi = [], [], []
    for i in range(v.size):
        if kinds[i] == "eq":
            rows.append(jac[[i], :]); lo.append(-np.inf); hi.append(np.inf)
        elif v[i] >= -act_tol * max(1.0, abs(v[i])):
            rows.append(jac[[i], :]); lo.append(0.0); hi.append(np.inf)
    n = spec.n
    for k in np.where(np.isfinite(spec.lb) & (x - spec.lb <= act_tol * np.maximum(1, abs(spec.lb))))[0]:
        e = csr_array(([-1.0], ([0], [k])), shape=(1, n)); rows.append(e); lo.append(0.0); hi.append(np.inf)
    for k in np.where(np.isfinite(spec.ub) & (spec.ub - x <= act_tol * np.maximum(1, abs(spec.ub))))[0]:
        e = csr_array(([1.0], ([0], [k])), shape=(1, n)); rows.append(e); lo.append(0.0); hi.append(np.inf)
    scale = max(1.0, float(np.max(np.abs(grad))))
    if not rows:
        return float(np.max(np.abs(grad)) / scale)
    a = vstack(rows).tocsr().T  # n x k
    res = lsq_linear(a, -grad, bounds=(np.array(lo), np.array(hi)), lsmr_tol="auto",
                     tol=1e-12, max_iter=2000)
    return float(np.max(np.abs(a @ res.x + grad)) / scale)


# --------------------------------------------------------------------- run
class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def run_one(task: dict) -> dict:
    from gemseo import execute_algo

    import gemseo_nlp  # noqa: F401

    spec = make_spec(task["problem"])
    algo = task["algo"]
    x0 = starting_point(spec, task.get("seed", 0))
    declare_linear = task.get("declare_linear", True)
    sparse = algo in SPARSE_OK and task.get("sparse", True)
    problem, counters = P.to_gemseo(spec, declare_linear=declare_linear, sparse=sparse, x0=x0)
    points = []
    # record every objective evaluation point (cheap copy)
    f_user = spec.f

    eval_budget = task.get("eval_budget", task.get("budget", 2000))

    def f_logged(x):
        if len(points) >= eval_budget:
            from gemseo.algos.stop_criteria import MaxIterReachedException

            raise MaxIterReachedException()
        points.append(np.array(x, float))
        return f_user(x)

    spec.f = f_logged
    settings = dict(ALGORITHMS[algo])
    settings.update(task.get("settings", {}))
    record = dict(task, n=spec.n, m=spec.m, m_lin=spec.m_lin, family=spec.family,
                  error="", message="")
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(task.get("timeout", 300)))
    t0 = time.perf_counter()
    try:
        result = execute_algo(problem, max_iter=task.get("budget", 2000), **settings)
        record["message"] = str(result.message)[:120]
    except _Timeout:
        record["error"] = "timeout"
    except Exception as error:  # noqa: BLE001
        record["error"] = f"{type(error).__name__}: {str(error)[:200]}"
        record["traceback"] = traceback.format_exc()[-1500:]
    finally:
        signal.alarm(0)
    record["time"] = time.perf_counter() - t0
    spec.f = f_user
    record.update({k: int(counters[k]) for k in ("f", "g", "c", "cj")})
    record["n_db"] = len(problem.database)
    # quality over evaluated points
    best_f, best_x, hist = np.inf, None, []
    for k, x in enumerate(points):
        viol = violation(spec, x)
        if viol <= FEAS_TOL:
            fx = float(spec.f(x))
            if fx < best_f:
                best_f, best_x = fx, x
                hist.append((k + 1, fx))
    record["f_best"] = best_f if best_x is not None else None
    record["history"] = hist
    if best_x is not None:
        record["viol"] = violation(spec, best_x)
        try:
            record["kkt"] = kkt_residual(spec, best_x)
        except Exception as error:  # noqa: BLE001
            record["kkt"] = None
            record["kkt_error"] = str(error)[:100]
    else:
        last = points[-1] if points else x0
        record["viol"] = violation(spec, last)
        record["kkt"] = None
    record["f_opt_known"] = spec.f_opt
    return record


def _child(task, conn):
    try:
        conn.send(run_one(task))
    except BaseException as error:  # noqa: BLE001
        conn.send(dict(task, error=f"crash: {error}"))
    conn.close()


def _run_with_hard_timeout(task, ctx):
    """Run a task in a forked process; kill it after timeout + 30 s (SIGALRM cannot
    interrupt long computations inside compiled solver code)."""
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(task, child))
    t0 = time.perf_counter()
    proc.start()
    child.close()
    limit = task.get("timeout", 300) + 30
    rec = None
    if parent.poll(limit):
        try:
            rec = parent.recv()
        except EOFError:
            rec = None
    proc.join(1)
    if proc.is_alive():
        proc.kill()
        proc.join()
    if rec is None:
        spec = P.make_spec(task["problem"])
        rec = dict(task, n=spec.n, m=spec.m, m_lin=spec.m_lin, family=spec.family,
                   error="timeout (killed)", message="", time=time.perf_counter() - t0,
                   f=0, g=0, c=0, cj=0, n_db=0, f_best=None, history=[], viol=None,
                   kkt=None, f_opt_known=spec.f_opt)
    return rec


def run_many(tasks, out_path, processes=3):
    """Run tasks with at most `processes` concurrent forked children, appending JSON
    lines to out_path (resumable)."""
    import multiprocessing as mp
    from concurrent.futures import ThreadPoolExecutor

    # warm imports in the parent so that forked children start fast
    import gemseo_nlp  # noqa: F401
    from gemseo import execute_algo  # noqa: F401

    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                done.add(json.loads(line)["id"])
    todo = [t for t in tasks if t["id"] not in done]
    print(f"{len(todo)} runs to do ({len(done)} already done)", flush=True)
    ctx = mp.get_context("fork")
    with ThreadPoolExecutor(processes) as pool, open(out_path, "a") as f:
        for i, rec in enumerate(pool.map(lambda t: _run_with_hard_timeout(t, ctx), todo)):
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
