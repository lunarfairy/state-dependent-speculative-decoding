"""Trace-driven experiments (Table 6, Figure 5, and the robustness checks of Section 6.7).

Selection of static benchmarks uses seeds 1-3; main, window, prompt-class, and even-arrival comparisons use seeds 11-20, while acceptance-mix, acceptance-sweep, and cost-sensitivity runs use seeds 11-15.
Whole-trace summaries discard the first 10% of requests in arrival order. The six windows include all arrivals.
"""
import os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
import model as M
import exp_trace as ET

t0 = time.time()
c, cp0 = CFG.class_params(0.05)
B, K = CFG.B_CAP, CFG.K_MAX
rhos = [0.3, 0.5, 0.7, 0.8, 0.9]
SEL, EVAL = [1, 2, 3], list(range(11, 21))


def log(msg):
    print(f"[{time.time()-t0:6.0f}s] {msg}", flush=True)


def best_static(st, names, alpha, cfun, rhos_, J, t0_=None, kmax2=K):
    grid = {}
    if J == 1:
        grid = {f"static ({k})": dict(policy="static", static_k=[k]) for k in range(K + 1)}
    else:
        grid = {f"static ({k1},{k2})": dict(policy="static", static_k=[k1, k2])
                for k1 in range(K + 1) for k2 in range(kmax2 + 1)}
    res = ET.run_policies(st, names, alpha, cfun, rhos_, SEL, grid, t0=t0_)
    m = res.groupby(["rho", "policy"])["mean"].mean().reset_index()
    return res, m.loc[m.groupby("rho")["mean"].idxmin()].set_index("rho")["policy"]


def parse_k(s):
    return [int(x) for x in s.split("(")[1].rstrip(")").split(",")]


# ---------------------------------------------------------------- Panel A: conversation trace alone
stA = ET.build_stream(("conv",))
alA = [cp0["conv"]["alpha"]]
gridA, bestA = best_static(stA, ["conv"], alA, c, rhos, 1)
gridA.to_csv(os.path.join(ET.OUT, "trace_single_conv_static_grid.csv"), index=False)
polA = ET.rules(1, ["AR", "token"]); polA["state-dependent"] = polA.pop("token")
polA.update({f"static k={k}": dict(policy="static", static_k=[k]) for k in (1, 2, 3)})
resA = ET.run_policies(stA, ["conv"], alA, c, rhos, EVAL, polA)
extra = []
for rho in rhos:
    k = parse_k(bestA[rho])
    r = ET.run_policies(stA, ["conv"], alA, c, [rho], EVAL, {"best static (hindsight)": dict(policy="static", static_k=k)})
    r["static_k"] = k[0]; extra.append(r)
resA = pd.concat([resA] + extra, ignore_index=True)
# capped utilisation of each static policy at the class-average costs (exact overload flag)
pA = dict(cp0["conv"]); ae = float(CFG.alpha_eff(pA["alpha"], pA["L"]))
mu0 = float(M.mu1(B, 0, c["a"], c["d"], pA["b"], pA["v"], ae, pA["L"]))
util = {k: mu0 / float(M.mu1(B, k, c["a"], c["d"], pA["b"], pA["v"], ae, pA["L"])) for k in range(K + 1)}
resA["util_capped_static"] = [util[int(p.split("=")[1])] * r if p.startswith("static k=") else np.nan
                              for p, r in zip(resA.policy, resA.rho)]
resA.to_csv(os.path.join(ET.OUT, "trace_single_conv_raw.csv"), index=False)
log("panel A done")

# ---------------------------------------------------------------- Panel B: merged code + conversation
names = ["code", "conv"]
st = ET.build_stream(("code", "conv"))
al = [cp0[n]["alpha"] for n in names]
gridB, bestB = best_static(st, names, al, c, rhos, 2)
gridB.to_csv(os.path.join(ET.OUT, "trace_twoclass_static_grid.csv"), index=False)
polB = ET.rules(2)
resB = ET.run_policies(st, names, al, c, rhos, EVAL, polB)
extra = []
for rho in rhos:
    k = parse_k(bestB[rho])
    r = ET.run_policies(st, names, al, c, [rho], EVAL, {"best static (hindsight)": dict(policy="static", static_k=k)})
    r["static_alloc"] = f"({k[0]},{k[1]})"; extra.append(r)
resB = pd.concat([resB] + extra, ignore_index=True)
resB.to_csv(os.path.join(ET.OUT, "trace_twoclass_raw.csv"), index=False)
summ = ET.ci(resB, "mean")
for col in ["mean_code", "mean_conv", "p95", "p99", "p999", "drift_ratio"]:
    summ = summ.join(ET.ci(resB, col))
summ.to_csv(os.path.join(ET.OUT, "trace_twoclass_summary.csv"))
print(summ["mean"].unstack("policy").round(1).to_string(), flush=True)
log("panel B done")

# ---------------------------------------------------------------- windows and burstiness (merged trace)
L = ET.class_stats(st, names); ae2 = list(CFG.alpha_eff(al, L))
rows = []
nwin = 6
win = np.minimum((st.t0_ms.values / st.t0_ms.max() * nwin).astype(int), nwin - 1)
import simwrap as SW
for rho in (0.5, 0.7):
    arr = ET.scale_to_load(st, rho, c)
    pols = dict(ET.rules(2, ["token", "time per token", "completion"]))
    pols["best static (hindsight)"] = dict(policy="static", static_k=parse_k(bestB[rho]))
    for pname, spec in pols.items():
        kw = dict(spec)
        if kw.get("w") == "inv_L":
            kw["w"] = list(1 / L)
        for seed in EVAL:
            T, _ = SW.run(arr, st.S.values, st.cls.values, st.C.values, al, c, B, K, palpha=ae2, seed=seed, **kw)
            for w_ in range(nwin):
                rows.append(dict(rho=rho, policy=pname, seed=seed, window=w_ + 1, mean=T[win == w_].mean()))
pd.DataFrame(rows).to_csv(os.path.join(ET.OUT, "trace_windows.csv"), index=False)
# evenly spaced arrivals over the same horizon, same order and sizes
t_even = np.linspace(0, st.t0_ms.max(), len(st))
gridE, bestE = best_static(st, names, al, c, [0.5, 0.7], 2, t0_=t_even)
resE = ET.run_policies(st, names, al, c, [0.5, 0.7], EVAL, ET.rules(2, ["token", "time per token"]), t0=t_even)
extra = []
for rho in (0.5, 0.7):
    r = ET.run_policies(st, names, al, c, [rho], EVAL,
                        {"best static (hindsight)": dict(policy="static", static_k=parse_k(bestE[rho]))}, t0=t_even)
    r["static_alloc"] = bestE[rho]; extra.append(r)
pd.concat([resE] + extra, ignore_index=True).to_csv(os.path.join(ET.OUT, "trace_even_arrivals.csv"), index=False)
log("windows and even arrivals done")

# ---------------------------------------------------------------- prompt-length classes (conversation trace)
conv = ET.build_stream(("conv",))
lo, hi = conv.C < 256, conv.C >= 2048
stX = conv[lo | hi].copy().reset_index(drop=True)
stX["cls"] = (stX.C < 256).astype(int)                 # class 0: long prompts, class 1: short prompts
stX["t0_ms"] = stX.t0_ms - stX.t0_ms.min()
alX = [0.71, 0.71]
resX = ET.run_policies(stX, ["long", "short"], alX, c, [0.5, 0.7, 0.8, 0.9], EVAL, ET.rules(2))
resX["mix"] = "extreme prompts"
st3 = conv.copy(); st3["cls"] = np.where(conv.C >= 2048, 0, np.where(conv.C < 256, 2, 1))
res3 = ET.run_policies(st3, ["long", "mid", "short"], [0.71] * 3, c, [0.5, 0.7, 0.8, 0.9], EVAL,
                       ET.rules(3, ["AR", "common depth", "token", "completion", "work", "time per token"]))
res3["mix"] = "all prompts, three classes"
pd.concat([resX, res3], ignore_index=True).to_csv(os.path.join(ET.OUT, "trace_prompt_classes.csv"), index=False)
log("prompt classes done")

# ---------------------------------------------------------------- acceptance and length-acceptance mixes
rng = np.random.default_rng(7)
stm = conv.copy(); stm["cls"] = (rng.random(len(stm)) >= 0.5).astype(int)
rows = []
for (ahi, alo) in [(0.9, 0.5), (0.9, 0.3)]:
    r = ET.run_policies(stm, ["hi", "lo"], [ahi, alo], c, [0.3, 0.5, 0.7, 0.8], EVAL[:5],
                        ET.rules(2, ["AR", "common depth", "token", "work", "time per token"]))
    r["alpha_hi"] = ahi; r["alpha_lo"] = alo; r["mix"] = "random halves"; rows.append(r)
med = np.median(conv.S)
for label, longer_easy in [("easy class longer", True), ("easy class shorter", False)]:
    s2 = conv.copy()
    s2["cls"] = np.where((conv.S > med) == longer_easy, 0, 1)   # class 0 is the easy class
    r = ET.run_policies(s2, ["easy", "hard"], [0.9, 0.3], c, [0.3, 0.5, 0.7], EVAL[:5],
                        ET.rules(2, ["AR", "common depth", "token", "completion", "work", "time per token"]))
    r["alpha_hi"] = 0.9; r["alpha_lo"] = 0.3; r["mix"] = label; rows.append(r)
pd.concat(rows, ignore_index=True).to_csv(os.path.join(ET.OUT, "trace_acceptance_mix_raw.csv"), index=False)
log("acceptance mixes done")

# ---------------------------------------------------------------- acceptance sweep in the Azure mix
rows = []
for a_code in [0.85, 0.95]:
    for a_conv in [0.40, 0.55, 0.71]:
        r = ET.run_policies(st, names, [a_code, a_conv], c, rhos, EVAL[:5],
                            ET.rules(2, ["AR", "common depth", "token", "completion", "time per token"]))
        r["alpha_code"] = a_code; r["alpha_conv"] = a_conv; rows.append(r)
pd.concat(rows, ignore_index=True).to_csv(os.path.join(ET.OUT, "trace_twoclass_heterogeneity_raw.csv"), index=False)
log("acceptance sweep done")

# ---------------------------------------------------------------- cost sensitivity (nu and d)
rows = []
for nu in [0.0, 0.025, 0.05, 0.10]:
    for ds in [0.25, 1.0]:
        cc, _ = CFG.class_params(nu); cc = dict(cc); cc["d"] = cc["d"] * ds
        r = ET.run_policies(st, names, al, cc, [0.3, 0.5, 0.7], EVAL[:5],
                            ET.rules(2, ["AR", "common depth", "token", "completion", "time per token"]))
        r["nu"] = nu; r["dscale"] = ds; rows.append(r)
pd.concat(rows, ignore_index=True).to_csv(os.path.join(ET.OUT, "trace_cost_sensitivity.csv"), index=False)
log("cost sensitivity done")
