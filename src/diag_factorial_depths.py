"""Mean draft depths of the optimal, token and time-per-token policies in the design with acceptance rates
0.9 and 0.3 at load 0.3 (Section 6.5), weighted by each policy's stationary law; output/factorial_depths.csv."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG
import mdp2 as M2
import run_factorial as RF

D, _ = RF.design_list()
dz = [d for d in D if d["name"] == "Acceptance 0.9/0.3"][0]
rows = []
for rho, N in [(0.3, 100), (0.5, 150)]:
    lam = RF.lam_for(dz, rho); ale = CFG.alpha_eff(dz["alpha"], dz["L"])
    S2 = M2.TwoClass(lam, dz["L"], ale, dz["a"], dz["d"], dz["b"], dz["v"], CFG.K_MAX, N, N, B=dz["cap"])
    pols = S2.policies()
    _, evopt, _ = S2.policy_iteration(pols["tpt"])
    acts = np.array(S2.actions)
    ko = acts[evopt["pol"]]
    for name, pol in [("optimal", evopt["pol"]), ("token", pols["token"]), ("time per token", pols["tpt"])]:
        ev = S2.evaluate(pol, bias=False); k = acts[pol]; pi = ev["pi"]
        r = dict(rho=rho, policy=name, ET=ev["ET"],
                 mean_depth_easy=float((pi * k[:, 0])[S2.dn1].sum() / pi[S2.dn1].sum()),
                 mean_depth_hard=float((pi * k[:, 1])[S2.dn2].sum() / pi[S2.dn2].sum()))
        if name == "token":
            po = evopt["pi"]
            r["share_opt_easy_shorter"] = float(po[S2.dn1 & (ko[:, 0] < k[:, 0])].sum() / po[S2.dn1].sum())
            r["share_opt_hard_longer"] = float(po[S2.dn2 & (ko[:, 1] > k[:, 1])].sum() / po[S2.dn2].sum())
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(CFG.HERE, "..", "output", "factorial_depths.csv"), index=False)
print(df.round(4).to_string())
