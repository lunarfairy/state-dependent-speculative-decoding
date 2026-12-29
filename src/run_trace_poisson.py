"""Shuffled Poisson-arrival control for the merged trace (Section 6.7 and Table EC.5).

The requests of the merged code + conversation trace keep their own output and prompt lengths, but their
order is shuffled and their arrival times are replaced by a Poisson process with the same number of
arrivals over the same horizon.  This removes the trace's burstiness and any correlation between arrival
time and request size.  Best static depths are re-selected on seeds 1-3; comparisons use seeds 11-20.
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
import exp_trace as ET

c, cp0 = CFG.class_params(0.05)
K = CFG.K_MAX
SEL, EVAL = [1, 2, 3], list(range(11, 21))
names = ["code", "conv"]
al = [cp0[n]["alpha"] for n in names]

st = ET.build_stream(("code", "conv"))
rng = np.random.default_rng(2024)
perm = rng.permutation(len(st))
sp = st.iloc[perm].reset_index(drop=True).copy()
H = st.t0_ms.max()
sp["t0_ms"] = np.sort(rng.uniform(0.0, H, len(sp)))

rows = []
for rho in (0.5, 0.7):
    grid = {f"static ({k1},{k2})": dict(policy="static", static_k=[k1, k2])
            for k1 in range(K + 1) for k2 in range(K + 1)}
    g = ET.run_policies(sp, names, al, c, [rho], SEL, grid)
    m = g.groupby("policy")["mean"].mean()
    best = m.idxmin()
    k = [int(x) for x in best.split("(")[1].rstrip(")").split(",")]
    pols = ET.rules(2, ["AR", "common depth", "token", "time per token", "completion"])
    pols["best static (hindsight)"] = dict(policy="static", static_k=k)
    r = ET.run_policies(sp, names, al, c, [rho], EVAL, pols)
    r["static_alloc"] = best
    rows.append(r)
res = pd.concat(rows, ignore_index=True)
res.to_csv(os.path.join(ET.OUT, "trace_poisson_arrivals.csv"), index=False)
print(res.groupby(["rho", "policy"])["mean"].mean().unstack("policy").round(1).to_string())
print(res.groupby("rho")["static_alloc"].first().to_string())
