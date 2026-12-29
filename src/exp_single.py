"""Single-class birth-death computations (Sections 4 and 6.3): exact stationary means with a batch cap."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
import model as M

OUT = os.path.join(CFG.HERE, "..", "output")
os.makedirs(OUT, exist_ok=True)


def setup(kind="conv", nu=0.05, alpha=None, dscale=1.0):
    """Class parameters for the single-class model.  p["alpha"] is the effective acceptance
    alpha (1 - 1/L) used by every formula; p["alpha_nom"] is the per-token acceptance rate."""
    c, cp = CFG.class_params(nu)
    p = dict(cp[kind]); p.update(a=c["a"], d=c["d"] * dscale)
    p["alpha_nom"] = p["alpha"] if alpha is None else alpha
    p["alpha"] = float(CFG.alpha_eff(p["alpha_nom"], p["L"]))
    return p


def kstar_table(p, B=CFG.B_CAP, K=CFG.K_MAX):
    return np.array([0] + [M.kstar_argmax(n, K, p["a"], p["d"], p["b"], p["v"], p["alpha"]) for n in range(1, B + 1)])


def ET_policy(p, lam, kvec, B=CFG.B_CAP):
    """kvec[n] = draft length used at batch size n (n = 0..B); beyond B the batch is full."""
    mu = lambda n: M.mu1(np.minimum(n, B), kvec[np.minimum(n, B)], p["a"], p["d"], p["b"], p["v"], p["alpha"], p["L"])
    tail = float(M.mu1(B, kvec[B], p["a"], p["d"], p["b"], p["v"], p["alpha"], p["L"]))
    return M.bd_moments(lam, mu, None, B=B, tail_mu=tail)[1]


def ar_capacity(p, B=CFG.B_CAP):
    return float(M.mu1(B, 0, p["a"], p["d"], p["b"], p["v"], p["alpha"], p["L"]))


def load_curves(p, rhos, kstatic=(0, 1, 2, 3, 4), B=CFG.B_CAP):
    ks = kstar_table(p, B)
    cap0 = ar_capacity(p, B)
    rows = []
    for rho in rhos:
        lam = rho * cap0
        r = dict(rho=rho, dynamic=ET_policy(p, lam, ks, B))
        for k in kstatic:
            r[f"static_k{k}"] = ET_policy(p, lam, np.full(B + 1, k), B)
        rows.append(r)
    df = pd.DataFrame(rows)
    st = df[[c for c in df.columns if c.startswith("static_")]]
    df["best_static"] = st.min(axis=1)
    df["best_static_k"] = st.idxmin(axis=1).str.replace("static_k", "").astype(int)
    return df
