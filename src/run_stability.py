"""Stability of multi-class rules (Proposition 3 and Section 6.6).

Part 1: the two-class example of Proposition 3 (K = 1, a = 1, d = 0, b = v = (1, 4), alpha = (0.5, 0.5),
L = (400, 100), lam = (0.0005, 0.00195)).  Base load 0.98 and effective load 0.98 (< 1), so ordinary decoding
and the work-weighted rule are stable, but the token rule is transient.  We numerically evaluate the fluid-band quantities on a dense grid and simulate the Markov chain (Gillespie) under each rule.
Part 2: a calibrated long/short-context mix in the capped step-level simulator.
"""
import os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
import simwrap as SW

OUT = os.path.join(CFG.HERE, "..", "output")
t0 = time.time()

# ------------------------------------------------------------------ Part 1: the example
a, d = 1.0, 0.0
b = np.array([1.0, 4.0]); v = np.array([1.0, 4.0]); L = np.array([400.0, 100.0])
alpha = np.array([0.5, 0.5]); ae = CFG.alpha_eff(alpha, L)
lam = np.array([0.0005, 0.00195]); K = 1
E = np.array([[1.0, 1.0 + ae[j]] for j in range(2)])
beff = np.array([min(b[j], (b[j] + v[j]) / E[j][1]) for j in range(2)])
facts = dict(alpha_eff_1=ae[0], alpha_eff_2=ae[1], rho_base=float(np.sum(lam * L * b)),
             rho_eff=float(np.sum(lam * L * beff)), beff_1=beff[0], beff_2=beff[1],
             index_token_2=ae[1] / v[1])


def fluid_rates(f, spec):
    """Fluid-scale departure rates (a -> 0) on the ray x/(x+y) = f; spec = (k1, k2)."""
    k1, k2 = spec
    den = f * (b[0] + v[0] * k1) + (1 - f) * (b[1] + v[1] * k2)
    return f * E[0][k1] / (L[0] * den), (1 - f) * E[1][k2] / (L[1] * den)


# token-rule region: k1 = 1 iff x < (ae1 + (4 ae1 - 1) y) / (1 - ae1)  (derived in EC.1)
slope = (4 * ae[0] - 1) / (1 - ae[0]); facts["token_region_slope"] = slope
fA = slope / (1 + slope); facts["token_region_f"] = fA
fs = np.linspace(1e-6, fA - 1e-6, 200001)
m1, m2 = fluid_rates(fs, (1, 0))
qx, qy = lam[0] - m1, lam[1] - m2
grow = (qx > 0) & (qy > 0)
facts["band_lo"], facts["band_hi"] = float(fs[grow].min()), float(fs[grow].max())
# invariant ray: qx / qy = f / (1 - f)
g = qx * (1 - fs) - qy * fs
i = np.flatnonzero(grow & (np.abs(g) == np.abs(g[grow]).min()))[0]
fstar = float(fs[i]); facts["f_star"] = fstar
facts["growth_rate_along_ray"] = float(qx[i] + qy[i])
delta = 0.25 * min(fstar - facts["band_lo"], facts["band_hi"] - fstar); facts["delta"] = delta
flo, fhi = fstar - delta, fstar + delta
band = (fs >= flo) & (fs <= fhi)
qu1 = (1 - flo) * qx - flo * qy; qu2 = fhi * qy - (1 - fhi) * qx
facts["min_qx_band"] = float(qx[band].min()); facts["min_qy_band"] = float(qy[band].min())
facts["min_qu1_lower_half"] = float(qu1[band & (fs <= fstar)].min())
facts["min_qu2_upper_half"] = float(qu2[band & (fs >= fstar)].min())
pd.Series(facts).to_csv(os.path.join(OUT, "stability_example_facts.csv"))
print(pd.Series(facts).to_string(), flush=True)


def action(rule, x, y):
    """Index rule actions for the example (enumeration over {0,1}^2 for present classes)."""
    if rule == "AR":
        return (0, 0)
    N = x + y
    if rule == "token":
        w = np.array([1.0, 1.0])
    elif rule == "work":
        w = beff
    elif rule == "tpt":
        w = np.array([min((a + N * (b[j] + v[j] * k)) / (N * E[j][k]) for k in (0, 1)) for j in range(2)])
    best, bk = -1, (0, 0)
    for k1 in ((0, 1) if x > 0 else (0,)):
        for k2 in ((0, 1) if y > 0 else (0,)):
            tau = a + d * max(k1, k2) + x * (b[0] + v[0] * k1) + y * (b[1] + v[1] * k2)
            r = (w[0] * x * E[0][k1] + w[1] * y * E[1][k2]) / tau
            if r > best * (1 + 1e-12):
                best, bk = r, (k1, k2)
    return bk


def gillespie(rule, T_end, x0, y0, seed, checkpoints):
    rng = np.random.default_rng(seed)
    x, y, t = x0, y0, 0.0; out = []; ci = 0
    cache = {}
    while ci < len(checkpoints):
        key = (x, y)
        if key not in cache:
            k1, k2 = action(rule, x, y)
            tau = a + d * max(k1, k2) + x * (b[0] + v[0] * k1) + y * (b[1] + v[1] * k2)
            mu1 = x * E[0][k1] / (L[0] * tau) if x > 0 else 0.0
            mu2 = y * E[1][k2] / (L[1] * tau) if y > 0 else 0.0
            cache[key] = (mu1, mu2)
            if len(cache) > 2_000_000:
                cache.clear()
        mu1, mu2 = cache[key]
        R = lam[0] + lam[1] + mu1 + mu2
        t += rng.exponential(1 / R)
        while ci < len(checkpoints) and t > checkpoints[ci]:
            out.append((checkpoints[ci], x, y)); ci += 1
        u = rng.random() * R
        if u < lam[0]:
            x += 1
        elif u < lam[0] + lam[1]:
            y += 1
        elif u < lam[0] + lam[1] + mu1:
            x -= 1
        else:
            y -= 1
    return out


rows = []
T_end = 4e8
cps = np.linspace(T_end / 20, T_end, 20)
for rule in ["token", "work", "tpt", "AR"]:
    for seed in range(3):
        for (tc, x, y) in gillespie(rule, T_end, 0, 0, seed, cps):
            rows.append(dict(rule=rule, seed=seed, t_ms=tc, n1=x, n2=y))
    print(rule, "simulated", f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "stability_example_paths.csv"), index=False)

# ------------------------------------------------------------------ Part 2: long/short contexts, capped
c, cp = CFG.class_params(0.05)
Lc = 200.0; al = [0.71, 0.71]; ale = list(CFG.alpha_eff(al, [Lc, Lc]))
Cb = np.array([8000.0, 500.0]); share = np.array([0.3, 0.7])
bb, vv = CFG.class_costs(c, Cb)
rows = []
B, KK = CFG.B_CAP, CFG.K_MAX
NREQ = 120000
for rho in [0.8, 0.9, 0.95]:
    lamtot = rho / np.sum(share * Lc * (bb + c["a"] / B))
    for rule, spec in {"AR": dict(policy="static", static_k=[0, 0]), "token": dict(policy="weighted", w=[1.0, 1.0]),
                       "work": dict(policy="work"), "time per token": dict(policy="tpt"),
                       "common depth": dict(policy="common")}.items():
        for seed in range(3):
            r = np.random.default_rng(300 + seed)
            arr = np.cumsum(r.exponential(1 / lamtot, NREQ))
            cls = (r.random(NREQ) >= share[0]).astype(int)
            S = r.geometric(1 / Lc, NREQ)
            T, info = SW.run(arr, S, cls, Cb[cls], al, c, B, KK, palpha=ale, fixed_cache=True, seed=seed + 1, **spec)
            q = NREQ // 4
            rows.append(dict(rho=rho, rule=rule, seed=seed, mean=T[NREQ // 10:].mean(),
                             drift_ratio=T[3 * q:].mean() / T[q:2 * q].mean(), mean_batch=info["mean_batch"]))
    print("context mix rho", rho, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "stability_context_mix.csv"), index=False)
print(pd.DataFrame(rows).groupby(["rho", "rule"])[["mean", "drift_ratio", "mean_batch"]].mean().round(3).to_string())
