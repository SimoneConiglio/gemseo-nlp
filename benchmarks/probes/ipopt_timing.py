"""Probe: IPOPT 3.11.9 (Debian, MUMPS, reference BLAS) internal timing at n=3000."""
import sys, time, numpy as np, cyipopt
n = int(sys.argv[1]); m = n // 10
rng = np.random.default_rng(0); S = np.array([rng.choice(n, 5, replace=False) for _ in range(m)])
t = rng.uniform(-2, 2, n)
class Pb:
    def objective(self, x): return float(np.sum((x - t) ** 2))
    def gradient(self, x): return 2 * (x - t)
    def constraints(self, x): return np.sum(x[S] ** 2, axis=1)
    def jacobian(self, x): return (2 * x[S]).ravel()
    def jacobianstructure(self): return np.repeat(np.arange(m), 5), S.ravel()
p = cyipopt.Problem(n=n, m=m, problem_obj=Pb(), lb=[-3] * n, ub=[3] * n, cl=[-1e20] * m, cu=[1.0] * m)
for k, v in [("hessian_approximation", "limited-memory"), ("print_level", 0), ("sb", "yes"), ("max_iter", 30),
             ("print_timing_statistics", "yes")] + [tuple(a.split("=")) for a in sys.argv[2:]]:
    p.add_option(k, int(v) if str(v).isdigit() else v)
t0 = time.perf_counter(); x, info = p.solve(rng.uniform(-1, 1, n)); print("n", n, "time", round(time.perf_counter() - t0, 2), info["status_msg"][:40])
