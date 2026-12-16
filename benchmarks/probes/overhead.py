"""Probe: solver-internal time per iteration vs n (30 evaluations, cheap functions).

SparseQC(n, n/10, n/10, n/10). Wall time of a 30-evaluation run minus nothing (the
functions are cheap numpy), so the time is dominated by the solver's linear algebra."""
import json, os, sys, time, multiprocessing as mp
os.environ["OMP_NUM_THREADS"] = "1"
from nlpbench.harness import _run_with_hard_timeout
out = []
for n in [100, 300, 1000, 3000]:
    k = n // 10
    for algo in ["SLSQP", "IPOPT_LM", "UNO_FILTERSQP", "UNO_IPM", "TRUST_CONSTR", "AL1+L-BFGS-B"]:
        r = _run_with_hard_timeout(dict(id="o", problem=f"sqc:{n}:{k}:{k}:{k}:0", algo=algo, seed=0,
                                        budget=30, eval_budget=30, timeout=120), mp.get_context("fork"))
        per = r["time"] / max(r["f"], 1)
        out.append(dict(n=n, algo=algo, time=r["time"], f=r["f"], per_eval=per, error=r["error"]))
        print(f"n={n:5d} {algo:14s} evals={r['f']:3d} time={r['time']:7.2f}s per-eval={per*1e3:9.1f} ms {r['error'][:20]}", flush=True)
json.dump(out, open("results/overhead.json", "w"), indent=1)
