"""Two-class Markov decision process for the Azure code + conversation mix (Table 3, Section 6.4).

Capped model (B = 256, random-order admission with mean composition), effective acceptance
alpha (1 - 1/L), loads rho = sum_j lam_j L_j (b_j + a/B).  For each load: index rules, static
benchmarks, the best common-depth policy (policy iteration restricted to equal depths) and the
unrestricted optimum, with numerical certificates and diagnostics.
"""
import os, sys, time, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
import mdp2 as M2

OUT = os.path.join(CFG.HERE, "..", "output")
B, K = CFG.B_CAP, CFG.K_MAX


def azure(nu=0.05, dscale=1.0):
    c, cp = CFG.class_params(nu)
    names = ["code", "conv"]
    L = np.array([cp[n]["L"] for n in names]); b = np.array([cp[n]["b"] for n in names])
    v = np.array([cp[n]["v"] for n in names]); al = np.array([cp[n]["alpha"] for n in names])
    p = np.array([cp[n]["rate_per_s"] for n in names]); p = p / p.sum()
    return c["a"], c["d"] * dscale, L, b, v, CFG.alpha_eff(al, L), p


def build(rho, a, d, L, b, v, ale, p, N1, N2, cap=B):
    lam = rho / np.sum(p * L * (b + a / B)) * p
    return M2.TwoClass(lam, L, ale, a, d, b, v, K, N1, N2, B=cap)


def solve_all(S2, static_search=True, restricted=True):
    rows, diag = {}, {}
    pols = S2.policies()
    evs = {}
    for name in ["token", "completion", "work", "tpt", "common"]:
        evs[name] = S2.evaluate(pols[name], bias=True)
    evs["AR"] = S2.evaluate(S2.static_policy(0, 0), bias=False)
    best = None
    for k in range(K + 1):
        ev = S2.evaluate(S2.static_policy(k, k), bias=False)
        if ev["edge_mass"] < 1e-8 and (best is None or ev["g"] < best[1]["g"]):
            best = (k, ev)
    evs["best common static"] = best[1]; diag["best_common_static_k"] = best[0]
    if static_search:
        bestc = None
        for k1 in range(K + 1):
            for k2 in range(K + 1):
                ev = S2.evaluate(S2.static_policy(k1, k2), bias=False)
                if ev["edge_mass"] < 1e-8 and (bestc is None or ev["g"] < bestc[1]["g"]):
                    bestc = ((k1, k2), ev)
        evs["best per-class static"] = bestc[1]; diag["best_perclass_static"] = list(bestc[0])
    start = min(["tpt", "token"], key=lambda n: evs[n]["g"])
    _, evopt, hist = S2.policy_iteration(pols[start])
    evs["MDP optimum"] = evopt
    diag.update(PI_start=start, PI_iters=evopt["iters"], PI_converged=evopt["converged"],
                PI_residual=evopt["residual"], bellman_lo=evopt["bounds"][0], bellman_hi=evopt["bounds"][1],
                g_opt=evopt["g"], states=S2.S)
    if restricted:
        _, evc, _ = S2.policy_iteration(pols["common"], mask=S2.common_mask)
        evs["best common-depth (MDP)"] = evc
        diag.update(common_PI_iters=evc["iters"], common_PI_converged=evc["converged"])
    return evs, evopt, diag


def diagnostics(S2, evs, evopt):
    out = {}
    for name in ["token", "completion", "tpt", "work"]:
        ds = S2.depth_stats(evs[name])
        out[f"{name}_p_unequal_mixed"] = ds["p_unequal_given_mixed"]
        out[f"{name}_mean_k1"] = ds["mean_k1"]; out[f"{name}_mean_k2"] = ds["mean_k2"]
    ds = S2.depth_stats(evopt)
    out["opt_p_unequal_mixed"] = ds["p_unequal_given_mixed"]
    # completion rule: conditional frequencies on mixed states (stationary, own law) and on the grid
    ev = evs["completion"]; k = np.array(S2.actions)[ev["pol"]]; pi = ev["pi"]; mix = S2.mixed
    out["completion_p_conv_zero_mixed"] = float(pi[mix & (k[:, 1] == 0)].sum() / pi[mix].sum())
    out["completion_p_code_ge5_mixed"] = float(pi[mix & (k[:, 0] >= 5)].sum() / pi[mix].sum())
    out["completion_grid_share_conv_zero_mixed"] = float(np.mean(k[mix, 1] == 0))
    # loss decomposition by state group, for each rule
    heavy = S2.M >= 90
    for name in ["token", "completion", "tpt", "common", "work"]:
        D = S2.loss_decomposition(evs[name], evopt)
        tot = D.sum()
        out[f"{name}_loss_rel"] = float(tot / evopt["g"])
        out[f"{name}_loss_share_mixed"] = float(D[mix].sum() / tot) if tot > 1e-12 else np.nan
        out[f"{name}_loss_share_heavy"] = float(D[heavy].sum() / tot) if tot > 1e-12 else np.nan
    # optimal marginal values: per-token weight ratio conversation / code on mixed states
    q = S2.marginal_ratio(evopt)
    out.update(opt_ratio_p05=q[0], opt_ratio_p50=q[1], opt_ratio_p95=q[2])
    we = S2.w_work(); out["work_ratio"] = float(we[1] / we[0])
    wt = S2.w_tpt(); pi = evopt["pi"]
    r = wt[:, 1] / wt[:, 0]; o = np.argsort(r); cw = np.cumsum(pi[o])
    out["tpt_ratio_p50"] = float(r[o][np.searchsorted(cw, 0.5)])
    # action agreement with the optimum under the optimum's law
    for name in ["token", "tpt"]:
        out[f"{name}_agree_opt"] = float(pi[evs[name]["pol"] == evopt["pol"]].sum())
    return out


if __name__ == "__main__":
    t0 = time.time()
    a, d, L, b, v, ale, p = azure()
    grids = {0.3: (40, 300), 0.5: (50, 450), 0.7: (60, 700), 0.8: (70, 900), 0.9: (80, 1300)}
    rows, diags = [], []
    for rho, (N1, N2) in grids.items():
        S2 = build(rho, a, d, L, b, v, ale, p, N1, N2)
        evs, evopt, dg = solve_all(S2, static_search=(rho <= 0.7), restricted=True)
        dg.update(diagnostics(S2, evs, evopt)); dg["rho"] = rho; dg["N1"], dg["N2"] = N1, N2
        dg["max_edge"] = max(e["edge_mass"] for e in evs.values())
        # grid check: optimum on a larger grid
        S2b = build(rho, a, d, L, b, v, ale, p, int(N1 * 1.25), int(N2 * 1.25))
        _, evb, _ = S2b.policy_iteration(S2b.policies()[dg["PI_start"]])
        dg["ET_opt_largergrid"] = evb["ET"]
        for name, ev in evs.items():
            rows.append(dict(rho=rho, policy=name, ET=ev["ET"], ET_code=ev["ET1"], ET_conv=ev["ET2"],
                             EN=ev["g"], edge=ev["edge_mass"], gap_pct=100 * (ev["g"] / evopt["g"] - 1)))
        diags.append(dg)
        print(f"rho={rho} done after {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "twoclass_azure.csv"), index=False)
        pd.DataFrame(diags).to_csv(os.path.join(OUT, "twoclass_azure_diag.csv"), index=False)
    print(pd.DataFrame(rows).pivot(index="policy", columns="rho", values="gap_pct").round(4).to_string())
    print(pd.DataFrame(diags).T.to_string())
