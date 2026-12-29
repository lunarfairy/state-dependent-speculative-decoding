"""Single-class exact computations: load curves (Figure 2), regime maps (Figure 1), sensitivity (Table EC.1).
All formulas use the effective acceptance alpha (1 - 1/L) (Lemma 1); loads are lam / mu(B, 0)."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
import model as M
import exp_single as ES

B, K = CFG.B_CAP, CFG.K_MAX

# Load curves for the conversation class
p = ES.setup("conv")
rhos = np.round(np.arange(0.05, 0.951, 0.05), 2)
df = ES.load_curves(p, rhos, kstatic=range(0, K + 1))
k03 = int(df.loc[np.isclose(df.rho, 0.3), "best_static_k"].iloc[0])
df["tuned_at_0.3"] = df[f"static_k{k03}"]
df["k_tuned_at_0.3"] = k03
df["gain_vs_AR_%"] = 100 * (1 - df.dynamic / df.static_k0)
df["gain_vs_best_static_%"] = 100 * (1 - df.dynamic / df.best_static)
df["regret_tuned_0.3_%"] = 100 * (df["tuned_at_0.3"] / df.dynamic - 1)
df.to_csv(os.path.join(ES.OUT, "single_conv_load_curves.csv"), index=False)
print(df[["rho", "static_k0", "dynamic", "best_static_k", "gain_vs_AR_%", "gain_vs_best_static_%",
          "regret_tuned_0.3_%"]].round(2).to_string())

# k*(n) for both calibrated classes and the regime constants
rows = []
for kind in ("conv", "code"):
    q = ES.setup(kind)
    U, D, lab, thr = M.regime(q["a"], q["d"], q["b"], q["v"], q["alpha"])
    U0, D0, lab0, thr0 = M.regime(q["a"], q["d"], q["b"], q["v"], q["alpha_nom"])
    ks = ES.kstar_table(q)
    np.save(os.path.join(ES.OUT, f"kstar_{kind}.npy"), ks)
    switches = {int(k): int(np.flatnonzero(ks[1:] == k)[0] + 1) for k in np.unique(ks[1:])}
    rows.append(dict(cls=kind, L=q["L"], alpha=q["alpha_nom"], alpha_eff=q["alpha"], b=q["b"], v=q["v"],
                     U=U, D=D, regime=lab, nbar=thr, U_nominal=U0, D_nominal=D0, nbar_nominal=thr0,
                     capped_gain=(U > B * D), k1=int(ks[1]), kB=int(ks[B]), first_n_by_k=str(switches),
                     cap_ratio=float(M.mu1(B, ks[B], q["a"], q["d"], q["b"], q["v"], q["alpha"], q["L"]) /
                                     ES.ar_capacity(q))))
pd.DataFrame(rows).to_csv(os.path.join(ES.OUT, "class_regimes.csv"), index=False)
print(pd.DataFrame(rows).round(5).to_string())

# Regime map over the per-token acceptance rate, conversation costs
alphas = np.round(np.arange(0.50, 0.951, 0.01), 2); ns = np.arange(1, B + 1)
ae = CFG.alpha_eff(alphas, p["L"])
kmap = np.array([[M.kstar_argmax(n, K, p["a"], p["d"], p["b"], p["v"], a_) for n in ns] for a_ in ae])
nbar = np.array([M.regime(p["a"], p["d"], p["b"], p["v"], a_)[3] for a_ in ae])
np.savez(os.path.join(ES.OUT, "regime_map_conv.npz"), alphas=alphas, ns=ns, kmap=kmap, nbar=nbar)

# Sensitivity (Table EC.1): verification overhead nu, acceptance, drafting cost d
rows = []
cases = [(nu, a_, 1.0) for nu in [0.0, 0.025, 0.05, 0.10] for a_ in [0.60, 0.71, 0.80]]
cases += [(0.05, 0.71, 0.25), (0.05, 0.71, 0.5)]
for nu, a_, ds in cases:
    q = ES.setup("conv", nu=nu, alpha=a_, dscale=ds)
    U, D, lab, thr = M.regime(q["a"], q["d"], q["b"], q["v"], q["alpha"])
    ks = ES.kstar_table(q); c0 = ES.ar_capacity(q)
    capd = float(M.mu1(B, ks[B], q["a"], q["d"], q["b"], q["v"], q["alpha"], q["L"]))
    r = dict(nu=nu, alpha=a_, dscale=ds, d=q["d"], U=U, D=D, regime=lab, nbar=thr, capped_gain=bool(U > B * D),
             k1=int(ks[1]), kB=int(ks[B]), cap_ratio=capd / c0)
    for rho in [0.3, 0.6, 0.9]:
        dd = ES.load_curves(q, [rho], kstatic=range(0, K + 1))
        r[f"gainAR_{rho}"] = 100 * (1 - dd.dynamic.iloc[0] / dd.static_k0.iloc[0])
        r[f"gainBS_{rho}"] = 100 * (1 - dd.dynamic.iloc[0] / dd.best_static.iloc[0])
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(ES.OUT, "sensitivity_single_conv.csv"), index=False)
print(pd.DataFrame(rows).round(3).to_string())
