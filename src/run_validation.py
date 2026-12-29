"""Table 2: exact formulas versus step-level simulation.

Panel A: one class (conversation and code costs), Poisson arrivals, geometric output lengths, fixed
caches (so that step times equal Eq. (2)), batch cap 256.  Panel B: the two-class code + conversation
mix with the same simplifications, against the capped two-class Markov chain.  Loads are fractions of
the no-speculation capacity of a full batch.  Intervals are Student t intervals over 5 replications.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
import model as M
import simwrap as SW
import exp_single as ES
import mdp2 as M2

B, K = CFG.B_CAP, CFG.K_MAX
NREQ, BURN, NREP = 150000, 15000, 5
tq = tdist.ppf(0.975, NREP - 1)


def single(kind):
    p = ES.setup(kind)
    a, d, b, v, al, L = p["a"], p["d"], p["b"], p["v"], p["alpha"], p["L"]
    cost_val = dict(a=a, d=d, beta=b, kap=0.0, kapd=0.0, dc=0.0, nu=v - b)  # step time equals Eq. (2)
    cap0 = ES.ar_capacity(p)
    kdyn = ES.kstar_table(p)
    pols = {"AR": 0, "k=1": 1, "k=2": 2, "k=3": 3, "k=4": 4, "state-dependent": None}
    rows = []
    for rho in [0.2, 0.4, 0.6, 0.8, 0.9]:
        lam = rho * cap0
        for name, k in pols.items():
            kvec = kdyn if k is None else np.full(B + 1, k)
            ET_ctmc = ES.ET_policy(p, lam, kvec)
            r_cap = lam / float(M.mu1(B, kvec[B], a, d, b, v, al, L))   # capped utilisation
            sims = []
            for seed in range(NREP):
                r = np.random.default_rng(100 + seed)
                arr = np.cumsum(r.exponential(1 / lam, NREQ)); S = r.geometric(1 / L, NREQ)
                z = np.zeros(NREQ)
                if k is None:
                    T, _ = SW.run(arr, S, z.astype(int), z, [p["alpha_nom"]], cost_val, B, K, "weighted",
                                  w=[1.0], palpha=[al], seed=seed + 1)
                else:
                    T, _ = SW.run(arr, S, z.astype(int), z, [p["alpha_nom"]], cost_val, B, K, "static",
                                  static_k=[k], palpha=[al], seed=seed + 1)
                sims.append(T[BURN:].mean())
            sims = np.array(sims)
            rows.append(dict(cls=kind, rho=rho, policy=name, util_capped=r_cap, ET_exact_ms=ET_ctmc,
                             ET_sim_ms=sims.mean(), ci95=tq * sims.std(ddof=1) / np.sqrt(NREP),
                             relerr=(sims.mean() - ET_ctmc) / ET_ctmc if np.isfinite(ET_ctmc) else np.nan))
    return rows


def twoclass():
    c, cp = CFG.class_params(0.05)
    names = ["code", "conv"]
    L = np.array([cp[n]["L"] for n in names]); b = np.array([cp[n]["b"] for n in names])
    v = np.array([cp[n]["v"] for n in names]); al = np.array([cp[n]["alpha"] for n in names])
    ale = CFG.alpha_eff(al, L); Cb = np.array([cp[n]["Cbar"] for n in names])
    p = np.array([cp[n]["rate_per_s"] for n in names]); p = p / p.sum()
    rows = []
    for rho, (N1, N2) in [(0.3, (40, 300)), (0.5, (50, 450)), (0.7, (60, 700))]:
        lamtot = rho / np.sum(p * L * (b + c["a"] / B))           # per ms
        lam = lamtot * p
        S2 = M2.TwoClass(lam, L, ale, c["a"], c["d"], b, v, K, N1, N2, B=B)
        pols = S2.policies(); pols["AR"] = S2.static_policy(0, 0)
        simspec = {"AR": dict(policy="static", static_k=[0, 0]), "token": dict(policy="weighted", w=[1.0, 1.0]),
                   "completion": dict(policy="weighted", w=list(1 / L)), "work": dict(policy="work"),
                   "tpt": dict(policy="tpt"), "common": dict(policy="common")}
        for name, spec in simspec.items():
            ev = S2.evaluate(pols[name], bias=False)
            sims = []
            for seed in range(NREP):
                r = np.random.default_rng(200 + seed)
                arr = np.cumsum(r.exponential(1 / lamtot, NREQ))
                cls = (r.random(NREQ) >= p[0]).astype(int)
                S = np.where(cls == 0, r.geometric(1 / L[0], NREQ), r.geometric(1 / L[1], NREQ))
                ctx = Cb[cls]
                T, _ = SW.run(arr, S, cls, ctx, al, c, B, K, palpha=ale, fixed_cache=True, seed=seed + 1, **spec)
                sims.append(T[BURN:].mean())
            sims = np.array(sims)
            rows.append(dict(cls="code+conv", rho=rho, policy=name, ET_exact_ms=ev["ET"], edge=ev["edge_mass"],
                             ET_sim_ms=sims.mean(), ci95=tq * sims.std(ddof=1) / np.sqrt(NREP),
                             relerr=(sims.mean() - ev["ET"]) / ev["ET"]))
        print("two-class rho", rho, "done", flush=True)
    return rows


if __name__ == "__main__":
    rows = single("conv") + single("code")
    df1 = pd.DataFrame(rows); df1.to_csv(os.path.join(ES.OUT, "validation_single.csv"), index=False)
    print(df1.round(4).to_string(), flush=True)
    df2 = pd.DataFrame(twoclass()); df2.to_csv(os.path.join(ES.OUT, "validation_twoclass.csv"), index=False)
    print(df2.round(4).to_string())
