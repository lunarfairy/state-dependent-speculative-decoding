"""Trace-driven step-level simulation on the Azure 2023 code + conversation traces (Section 6.7).

Arrival times keep the trace's order and burstiness; time is rescaled so that the offered load equals
rho = (1/H) * sum_i S_i * (a/B + beta + kap * (C_i + S_i/2)), the fraction of the no-speculation capacity
of a full batch.  Each request keeps its own prompt length C_i and output length S_i; acceptances are
Bernoulli(alpha_class).  Policies use the effective rates alpha (1 - 1/L_class).
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
import simwrap as SW

OUT = os.path.join(CFG.HERE, "..", "output")
os.makedirs(OUT, exist_ok=True)
BURN = 0.10          # share of requests (in arrival order) discarded as warm-up


def build_stream(kinds=("code", "conv")):
    parts = []
    for j, kind in enumerate(kinds):
        d = CFG.load_trace(kind)
        parts.append(pd.DataFrame(dict(abs_s=d.abs_s.values, S=d.GeneratedTokens.values,
                                       C=d.ContextTokens.values, cls=j)))
    st = pd.concat(parts).sort_values("abs_s", kind="stable").reset_index(drop=True)
    st["t0_ms"] = (st.abs_s - st.abs_s.min()) * 1e3
    return st


def scale_to_load(st, rho, c, t0=None):
    work = np.sum(st.S * (c["a"] / CFG.B_CAP + c["beta"] + c["kap"] * (st.C + st.S / 2)))
    t0 = st.t0_ms.values if t0 is None else t0
    H = t0.max()
    return t0 * (work / (rho * H))


def summarize(T, cls, names, burn_frac=BURN):
    out = {}
    N = len(T); n0 = int(burn_frac * N)
    Tb = T[n0:]; cb = cls[n0:]
    out["mean"] = Tb.mean(); out["p95"] = np.quantile(Tb, 0.95); out["p99"] = np.quantile(Tb, 0.99)
    out["p999"] = np.quantile(Tb, 0.999); out["mean_noburn"] = T.mean()
    for j, nm in enumerate(names):
        out[f"mean_{nm}"] = Tb[cb == j].mean()
    q = N // 4                                   # transient-overload indicator
    out["drift_ratio"] = T[3 * q:].mean() / T[q:2 * q].mean()
    return out


def class_stats(st, names):
    L = np.array([st.S[st.cls == j].mean() for j in range(len(names))])
    return L


def run_policies(st, names, alpha, c, rhos, seeds, policies, t0=None):
    """alpha: per-token acceptance per class; policies get alpha_eff from the stream's class means."""
    L = class_stats(st, names)
    ae = list(CFG.alpha_eff(alpha, L))
    rows = []
    for rho in rhos:
        arr = scale_to_load(st, rho, c, t0)
        for pname, spec in policies.items():
            for seed in seeds:
                kw = dict(spec)
                if kw.get("w") == "inv_L":
                    kw["w"] = list(1 / L)
                T, info = SW.run(arr, st.S.values, st.cls.values, st.C.values, list(alpha), c, CFG.B_CAP,
                                 CFG.K_MAX, palpha=ae, seed=seed, **kw)
                r = summarize(T, st.cls.values, names)
                r.update(rho=rho, policy=pname, seed=seed, mean_batch=info["mean_batch"],
                         spec_share=info["spec_token_share"])
                rows.append(r)
    return pd.DataFrame(rows)


def ci(df, col, keys=("rho", "policy")):
    g = df.groupby(list(keys))[col]
    m = g.mean(); s = g.std(ddof=1); n = g.count()
    from scipy.stats import t
    return pd.DataFrame({col: m, col + "_ci95": t.ppf(0.975, n - 1) * s / np.sqrt(n)})


RULES = {"AR": dict(policy="static", static_k=None), "common depth": dict(policy="common"),
         "token": dict(policy="weighted", w=None), "completion": dict(policy="weighted", w="inv_L"),
         "work": dict(policy="work"), "time per token": dict(policy="tpt")}


def rules(J, which=None):
    out = {}
    for k, v in RULES.items():
        if which is not None and k not in which:
            continue
        v = dict(v)
        if v.get("static_k", 0) is None:
            v["static_k"] = [0] * J
        if v.get("w", 0) is None:
            v["w"] = [1.0] * J
        out[k] = v
    return out
