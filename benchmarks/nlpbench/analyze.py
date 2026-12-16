"""Analyse results/*.jsonl: tables (markdown), paired statistics and figures.

Definitions
- instance: (problem, starting-point seed); E4 instances ignore the linear declaration.
- f_ref: min(known optimum, best feasible f found by any configuration on the instance).
- success(tau): best feasible f (violation <= 1e-6) within tau*max(1,|f_ref|) of f_ref.
- KKT success: relative KKT residual <= 1e-5 at that point (local optimality,
  independent of which local minimum was reached).
- cost: user-level objective evaluations + objective gradient evaluations (f + g),
  a gradient costing about one evaluation (adjoint). Nonlinear constraint values and
  Jacobians (c, cj) are reported separately.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

TAU = 1e-6
OUT = Path("results/report")
# Color follows the algorithm (validated default categorical slots, fixed order).
COLORS = {
    "SLSQP": "#257de0", "AL1+L-BFGS-B": "#f47230", "IPOPT_LM": "#00b894",
    "UNO_FILTERSQP": "#f2a600", "UNO_IPM": "#ee7fac", "TRUST_CONSTR": "#008a17",
    "L-BFGS-B": "#6a4ce2", "L-BFGS-B(tight)": "#6a4ce2",
}
STYLE = {"L-BFGS-B(tight)": "--"}
MARK = {"SLSQP": "o", "AL1+L-BFGS-B": "s", "IPOPT_LM": "D", "UNO_FILTERSQP": "^",
        "UNO_IPM": "v", "TRUST_CONSTR": "P", "L-BFGS-B": "X", "L-BFGS-B(tight)": "x"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.8,
                     "axes.edgecolor": "#999999", "text.color": "#191919",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "lines.linewidth": 2, "lines.markersize": 7})


def load(exp):
    path = Path(f"results/{exp}.jsonl")
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open()]


def inst(r):
    return (r["problem"], r["seed"])


def annotate(rs):
    best = defaultdict(lambda: math.inf)
    for r in rs:
        if r["f_best"] is not None:
            best[inst(r)] = min(best[inst(r)], r["f_best"])
        if r.get("f_opt_known") is not None:
            best[inst(r)] = min(best[inst(r)], r["f_opt_known"])
    for r in rs:
        fref = best[inst(r)]
        r["f_ref"] = fref
        fb = r["f_best"]
        r["ok"] = fb is not None and fb - fref <= TAU * max(1.0, abs(fref))
        r["ok4"] = fb is not None and fb - fref <= 1e-4 * max(1.0, abs(fref))
        r["kkt_ok"] = r.get("kkt") is not None and r["kkt"] <= 1e-5
        r["cost"] = r["f"] + r["g"]
        r["ferr"] = None if fb is None else max(fb - fref, 0.0) / max(1.0, abs(fref))
    return rs


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else float("nan")


def summary_table(rs, group=("algo",)):
    rows = defaultdict(list)
    for r in rs:
        rows[tuple(r[g] for g in group)].append(r)
    head = list(group) + ["runs", "success(1e-6)", "success(1e-4)", "KKT≤1e-5",
                          "median rel. f err", "median f+g", "median f+g (succ.)",
                          "median c+cj", "median time [s]", "errors/timeouts"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    def _k(k):
        return tuple((0, x, "") if isinstance(x, (int, float)) else (1, 0, str(x)) for x in k)

    for key in sorted(rows, key=_k):
        g = rows[key]
        n = len(g)
        lines.append("| " + " | ".join(
            [str(k) for k in key]
            + [str(n), f"{sum(r['ok'] for r in g) / n:.0%}", f"{sum(r['ok4'] for r in g) / n:.0%}",
               f"{sum(r['kkt_ok'] for r in g) / n:.0%}",
               f"{med([r['ferr'] for r in g]):.1e}",
               f"{med([r['cost'] for r in g]):.0f}",
               f"{med([r['cost'] for r in g if r['ok']]):.0f}",
               f"{med([r['c'] + r['cj'] for r in g]):.0f}",
               f"{med([r['time'] for r in g]):.3g}",
               str(sum(bool(r['error']) for r in g))]) + " |")
    return "\n".join(lines)


def paired(rs, ref, others, key=inst, label=""):
    by = defaultdict(dict)
    for r in rs:
        by[key(r)][r["algo"] if not label else r[label]] = r
    lines = ["| config | vs | pairs (both succ.) | median cost ratio | Wilcoxon p (cost) |"
             " succ. only this / only ref | exact binomial p (success) |", "|---|---|---|---|---|---|---|"]
    for a in others:
        pairs = [(d[a], d[ref]) for d in by.values() if a in d and ref in d]
        both = [(x, y) for x, y in pairs if x["ok"] and y["ok"]]
        if len(both) >= 5:
            ca = np.array([x["cost"] for x, _ in both], float)
            cr = np.array([y["cost"] for _, y in both], float)
            ratio = float(np.median(ca / cr))
            try:
                p = wilcoxon(ca, cr).pvalue
            except ValueError:
                p = float("nan")
        else:
            ratio, p = float("nan"), float("nan")
        only_a = sum(x["ok"] and not y["ok"] for x, y in pairs)
        only_r = sum(y["ok"] and not x["ok"] for x, y in pairs)
        pb = binomtest(only_a, only_a + only_r).pvalue if only_a + only_r else float("nan")
        lines.append(f"| {a} | {ref} | {len(both)}/{len(pairs)} | {ratio:.2f} | {p:.2g} | "
                     f"{only_a} / {only_r} | {pb:.2g} |")
    return "\n".join(lines)


def data_profile(rs, algos, path, title):
    """Moré-Wild data profile: share of instances solved (tau=1e-6) within a budget of
    kappa*(n+1) objective evaluations."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    kappas = np.logspace(0, 3, 200)
    insts = sorted({inst(r) for r in rs})
    for a in algos:
        rows = {inst(r): r for r in rs if r["algo"] == a}
        if not rows:
            continue
        needed = []
        for i in insts:
            r = rows.get(i)
            if r is None:
                needed.append(math.inf)
                continue
            target = r["f_ref"] + TAU * max(1.0, abs(r["f_ref"]))
            k = next((k for k, fv in r["history"] if fv <= target), math.inf)
            needed.append(k / (r["n"] + 1))
        needed = np.array(needed)
        ax.plot(kappas, [(needed <= k).mean() for k in kappas], color=COLORS[a],
                ls=STYLE.get(a, "-"), label=a)
    ax.set_xscale("log")
    ax.set_xlabel("objective evaluations / (n+1)")
    ax.set_ylabel(f"share of instances solved (τ={TAU:g})")
    ax.set_ylim(0, 1.02)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def performance_profile(rs, algos, path, title):
    """Dolan-Moré profile on cost f+g; failures count as infinite cost."""
    by = defaultdict(dict)
    for r in rs:
        by[inst(r)][r["algo"]] = r["cost"] if r["ok"] else math.inf
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    taus = np.logspace(0, 2, 200)
    for a in algos:
        ratios = []
        for d in by.values():
            best = min(d.values())
            if not math.isfinite(best):
                continue
            ratios.append(d.get(a, math.inf) / best)
        ratios = np.array(ratios)
        if ratios.size:
            ax.plot(taus, [(ratios <= t).mean() for t in taus], color=COLORS[a],
                    ls=STYLE.get(a, "-"), label=a)
    ax.set_xscale("log")
    ax.set_xlabel("cost ratio to the best configuration (f+g)")
    ax.set_ylabel("share of instances")
    ax.set_ylim(0, 1.02)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def scaling(rs, xkey, algos, path, title, xlabel, ok_key="ok4",
            ok_label="success rate (τ=1e-4)"):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for a in algos:
        g = defaultdict(list)
        for r in rs:
            if r["algo"] == a:
                g[r[xkey]].append(r)
        xs = sorted(g)
        if not xs:
            continue
        kw = dict(color=COLORS[a], ls=STYLE.get(a, "-"), marker=MARK[a], label=a)
        axes[0].plot(xs, [med([r["time"] for r in g[x]]) for x in xs], **kw)
        xc = [x for x in xs if any(r[ok_key] for r in g[x])]
        axes[1].plot(xc, [med([r["cost"] for r in g[x] if r[ok_key]]) for x in xc], **kw)
        axes[2].plot(xs, [np.mean([r[ok_key] for r in g[x]]) for x in xs], **kw)
    for ax, lab in zip(axes, ["median wall time [s] (timeouts at limit)",
                              "median cost f+g (successful runs)", ok_label]):
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(lab)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[2].set_ylim(-0.02, 1.02)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Benchmark results (generated by nlpbench/analyze.py)\n",
          "Success: best feasible objective (violation ≤ 1e-6) within τ·max(1,|f_ref|) of "
          "f_ref = min(known optimum, best found on the instance). Cost = objective "
          "evaluations + objective gradients (user-level counts). KKT: relative "
          "stationarity residual with sign-constrained multipliers on active constraints.\n"]
    main_algos = ["SLSQP", "AL1+L-BFGS-B", "IPOPT_LM", "UNO_FILTERSQP", "UNO_IPM", "TRUST_CONSTR"]

    e1 = annotate(load("E1"))
    if e1:
        md += ["## E1: Hock–Schittkowski subset + Power2 (15 problems × 10 starting points)\n",
               summary_table(e1), "\n### Paired comparison with SLSQP (instances = problem × start)\n",
               paired(e1, "SLSQP", [a for a in sorted({r['algo'] for r in e1}) if a != "SLSQP"]), ""]
        data_profile(e1, main_algos, OUT / "E1_data_profile.png",
                     "E1 · HS + Power2 · data profile (τ=1e-6)")
        performance_profile(e1, main_algos, OUT / "E1_performance_profile.png",
                            "E1 · HS + Power2 · performance profile on f+g")

    e2 = annotate(load("E2"))
    if e2:
        for r in e2:
            r["fam"] = r["problem"].split(":")[0]
        for fam, name in [("chained", "chained Rosenbrock + trig-exp equalities (m = n−2)"),
                          ("sqc", "SparseQC (m_eq = m_ineq = m_lin = n/10)")]:
            sub = [r for r in e2 if r["fam"] == fam]
            md += [f"## E2: scaling in n — {name}\n", summary_table(sub, ("n", "algo")), ""]
            if fam == "chained":  # several local minima: judge convergence by KKT
                scaling(sub, "n", main_algos, OUT / f"E2_scaling_n_{fam}.png",
                        f"E2 · scaling in n · {name}", "number of variables n",
                        ok_key="kkt_ok", ok_label="KKT point reached (≤1e-5)")
            else:
                scaling(sub, "n", main_algos, OUT / f"E2_scaling_n_{fam}.png",
                        f"E2 · scaling in n · {name}", "number of variables n")
    e3 = annotate(load("E3"))
    if e3:
        md += ["## E3: scaling in m at n = 500 (SparseQC, m = 3k)\n", summary_table(e3, ("m", "algo")), ""]
        scaling(e3, "m", main_algos, OUT / "E3_scaling_m.png",
                "E3 · scaling in m at n = 500 · SparseQC", "number of constraints m")
    e4 = load("E4")
    if e4:
        for r in e4:
            r["decl"] = "linear" if r["declare_linear"] else "generic"
        e4 = annotate(e4)
        md += ["## E4: linear constraints declared linear vs as generic functions (n = 200)\n",
               summary_table(e4, ("problem", "algo", "decl")) if False else summary_table(e4, ("algo", "decl")),
               "\n### Paired: declared linear vs generic, per algorithm (instances = problem)\n"]
        for a in sorted({r["algo"] for r in e4}):
            sub = [dict(r, algo=r["decl"]) for r in e4 if r["algo"] == a]
            md += [f"**{a}**\n", paired(sub, "generic", ["linear"]), ""]
            tl = {r["problem"]: r["time"] for r in e4 if r["algo"] == a and r["decl"] == "linear"}
            tg = {r["problem"]: r["time"] for r in e4 if r["algo"] == a and r["decl"] == "generic"}
            common = sorted(set(tl) & set(tg))
            if len(common) >= 5:
                ratio = np.median([tl[k] / tg[k] for k in common])
                p = wilcoxon([tl[k] for k in common], [tg[k] for k in common]).pvalue
                md += [f"Median wall-time ratio linear/generic: {ratio:.2f} (Wilcoxon p = {p:.2g}, "
                       f"{len(common)} pairs).\n"]
    e5 = annotate(load("E5"))
    if e5:
        algos5 = ["L-BFGS-B", "L-BFGS-B(tight)", "SLSQP", "IPOPT_LM", "UNO_FILTERSQP", "UNO_IPM",
                  "TRUST_CONSTR"]
        md += ["## E5: bound-constrained generalized Rosenbrock (n ∈ {10, 100, 1000}, 10 random starts)\n",
               summary_table(e5, ("n", "algo")),
               "\n### Paired comparison with L-BFGS-B (GEMSEO defaults)\n",
               paired(e5, "L-BFGS-B", [a for a in sorted({r['algo'] for r in e5}) if a != "L-BFGS-B"]), ""]
        scaling(e5, "n", algos5, OUT / "E5_scaling_bound.png",
                "E5 · bound-only Rosenbrock · scaling in n", "number of variables n")
        performance_profile(e5, algos5, OUT / "E5_performance_profile.png",
                            "E5 · bound-only · performance profile on f+g")
    e6 = load("E6")
    if e6:
        for r in e6:
            r["config"] = f"{r['algo']} [{r['variant']}]"
            r["fam"] = r["problem"].split(":")[0]
        e6 = annotate(e6)
        md += ["## E6: settings sensitivity (bound-only Rosenbrock n=100 ×10; SparseQC n=300, m=90 ×5)\n",
               summary_table(e6, ("fam", "config")), ""]
    (OUT / "RESULTS.md").write_text("\n".join(md))
    print((OUT / "RESULTS.md").read_text())


if __name__ == "__main__":
    sys.exit(main())
