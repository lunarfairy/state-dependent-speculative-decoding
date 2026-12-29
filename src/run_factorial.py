"""Factorial study of multi-class speculation rules (Table 4, Section 6.5).

Two-class designs that separate the three ways classes differ (acceptance, output length, cache cost)
and their associations, with equal arrival rates or equal work shares.  Each design is solved as a
capped average-cost MDP (B = 256) at loads 0.3, 0.5 and 0.7 (fraction of the no-speculation capacity
of a full batch); the stylized design is uncapped.  Index rules are compared with the optimum and with
the best common-depth policy.
"""
import os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
import mdp2 as M2

OUT = os.path.join(CFG.HERE, "..", "output")
B, K = CFG.B_CAP, CFG.K_MAX
c, cp = CFG.class_params(0.05)
a0, d0 = c["a"], c["d"]
cv, cd = cp["conv"], cp["code"]


def context_split():
    d = CFG.load_trace("conv")
    hi = d[d.ContextTokens >= 2048]; lo = d[d.ContextTokens < 256]
    out = []
    for part in (hi, lo):
        S = part.GeneratedTokens.values.astype(float); C = part.ContextTokens.values.astype(float)
        Cb = CFG.cbar(S, C); b, v = CFG.class_costs(c, Cb)
        out.append(dict(L=S.mean(), b=b, v=v, Cbar=Cb, n=len(part)))
    return out


def design_list():
    Lc, bc, vc = cv["L"], cv["b"], cv["v"]
    D = []
    def add(name, group, al, L, b, v, share, a=a0, d=d0, cap=B):
        D.append(dict(name=name, group=group, alpha=np.array(al, float), L=np.array(L, float),
                      b=np.array(b, float), v=np.array(v, float), share=np.array(share, float), a=a, d=d, cap=cap))
    eq = [0.5, 0.5]
    add("Acceptance 0.9/0.5", "acceptance", [0.9, 0.5], [Lc, Lc], [bc, bc], [vc, vc], eq)
    add("Acceptance 0.9/0.3", "acceptance", [0.9, 0.3], [Lc, Lc], [bc, bc], [vc, vc], eq)
    add("Easy class longer", "length x acceptance", [0.9, 0.3], [211.1, 140.0], [bc, bc], [vc, vc], eq)
    add("Easy class shorter", "length x acceptance", [0.9, 0.3], [140.0, 211.1], [bc, bc], [vc, vc], eq)
    Ld = cd["L"]
    add("Length only, equal work", "length", [0.71, 0.71], [Ld, Lc], [bc, bc], [vc, vc], [1 / Ld, 1 / Lc])
    add("Code and conversation, equal work", "length x acceptance x cost", [0.85, 0.71], [Ld, Lc],
        [cd["b"], bc], [cd["v"], vc], [1 / (Ld * cd["b"]), 1 / (Lc * bc)])
    cs = context_split()
    add("Long and short prompts (trace mix)", "cost", [0.71, 0.71], [cs[0]["L"], cs[1]["L"]],
        [cs[0]["b"], cs[1]["b"]], [cs[0]["v"], cs[1]["v"]], [cs[0]["n"], cs[1]["n"]])
    add("Long and short prompts, equal work", "cost", [0.71, 0.71], [cs[0]["L"], cs[1]["L"]],
        [cs[0]["b"], cs[1]["b"]], [cs[0]["v"], cs[1]["v"]],
        [1 / (cs[0]["L"] * cs[0]["b"]), 1 / (cs[1]["L"] * cs[1]["b"])])
    add("Stylized cost and length", "cost x length", [0.8, 0.8], [20.0, 80.0], [4.0, 1.0], [3.3, 0.9], eq,
        a=1.0, d=0.1, cap=None)
    return D, cs


def lam_for(dz, rho):
    p = dz["share"] / dz["share"].sum()
    if dz["cap"] is None:
        return rho / np.sum(p * dz["L"] * dz["b"]) * p
    return rho / np.sum(p * dz["L"] * (dz["b"] + dz["a"] / dz["cap"])) * p


def run_design(dz, rho, N0):
    lam = lam_for(dz, rho)
    ale = CFG.alpha_eff(dz["alpha"], dz["L"])
    N = N0
    for attempt in range(4):
        S2 = M2.TwoClass(lam, dz["L"], ale, dz["a"], dz["d"], dz["b"], dz["v"], K, N, N, B=dz["cap"])
        pols = S2.policies(); pols["AR"] = S2.static_policy(0, 0)
        evs = {n: S2.evaluate(p_, bias=False) for n, p_ in pols.items()}
        start = min(["tpt", "token", "work"], key=lambda n: evs[n]["g"] if evs[n]["edge_mass"] < 1e-6 else np.inf)
        _, evopt, _ = S2.policy_iteration(pols[start])
        _, evc, _ = S2.policy_iteration(pols["common"], mask=S2.common_mask)
        key_edges = [evopt["edge_mass"], evc["edge_mass"]] + [evs[n]["edge_mass"] for n in ("tpt", "work")]
        if max(key_edges) < 1e-10:
            break
        N = int(N * 1.35)
    row = dict(design=dz["name"], group=dz["group"], rho=rho, grid=N, MDP=evopt["ET"], PI_iters=evopt["iters"],
               PI_converged=evopt["converged"], residual=evopt["residual"], bellman_lo=evopt["bounds"][0],
               bellman_hi=evopt["bounds"][1], g_opt=evopt["g"], common_MDP=evc["ET"],
               common_MDP_gap=100 * (evc["g"] / evopt["g"] - 1), max_edge_key=max(key_edges))
    for n, ev in evs.items():
        unstable = ev["edge_mass"] > 1e-6
        row[n] = np.nan if unstable else ev["ET"]
        row[n + "_gap"] = np.nan if unstable else 100 * (ev["g"] / evopt["g"] - 1)
        row[n + "_edge"] = ev["edge_mass"]
    row["tpt_agree_opt"] = float(evopt["pi"][evs["tpt"]["pol"] == evopt["pol"]].sum())
    row["token_agree_opt"] = float(evopt["pi"][evs["token"]["pol"] == evopt["pol"]].sum())
    return row


if __name__ == "__main__":
    t0 = time.time()
    D, cs = design_list()
    pd.DataFrame([dict(name=d["name"], group=d["group"], alpha=list(d["alpha"]), L=list(np.round(d["L"], 3)),
                       b=list(np.round(d["b"], 5)), v=list(np.round(d["v"], 5)),
                       share=list(np.round(d["share"] / d["share"].sum(), 4)), a=d["a"], d=d["d"], cap=d["cap"])
                  for d in D]).to_csv(os.path.join(OUT, "factorial_designs.csv"), index=False)
    pd.DataFrame(cs).to_csv(os.path.join(OUT, "context_split_classes.csv"), index=False)
    rows = []
    for dz in D:
        for rho, N0 in [(0.3, 100), (0.5, 150), (0.7, 220)]:
            rows.append(run_design(dz, rho, N0))
            print(f"{dz['name']} rho={rho} done after {time.time()-t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "factorial.csv"), index=False)
    df = pd.DataFrame(rows)
    print(df[["design", "rho", "AR_gap", "common_gap", "common_MDP_gap", "token_gap", "completion_gap",
              "work_gap", "tpt_gap"]].round(3).to_string())
