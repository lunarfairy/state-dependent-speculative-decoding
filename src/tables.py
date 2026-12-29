"""Write the LaTeX tables of the paper from the experiment outputs.

Main text: Tables 1-6.  Electronic companion: Tables EC.1-EC.9.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG

OUT = os.path.join(CFG.HERE, "..", "output")
TAB = os.path.join(CFG.HERE, "..", "tables")
os.makedirs(TAB, exist_ok=True)


def rd(name):
    return pd.read_csv(os.path.join(OUT, name))


def wr(name, lines):
    open(os.path.join(TAB, name), "w").write("\n".join(lines) + "\n")


def ms(x):
    if x is None or not np.isfinite(x):
        return "unstable"
    return f"{x:,.0f}"


def pct(x, nd=2, tiny=1e-3):
    if x is None or not np.isfinite(x):
        return "unst."
    if abs(x) < tiny:
        return r"$<$0.001" if nd >= 3 or tiny == 1e-3 else "0.00"
    return f"{x:.{nd}f}"


def sci(x, nd=2):
    s = f"{x:.{nd}e}"
    m, e = s.split("e")
    return rf"${m}\times 10^{{{int(e)}}}$"


def notes(text, width="0.97"):
    return r"\par\smallskip\parbox{" + width + r"\textwidth}{\footnotesize \emph{Notes.} " + text + "}"


# ---------------------------------------------------------------------------------------- Table 1
def table1():
    c, cp = CFG.class_params(0.05)
    reg = rd("class_regimes.csv").set_index("cls")
    rows = {}
    tok = {}
    for kind in ("code", "conv"):
        d = CFG.load_trace(kind); p = cp[kind]
        S = d.GeneratedTokens.astype(float); C = d.ContextTokens.astype(float)
        ia = np.diff(np.sort(d.t_s.values))
        tok[kind] = S.sum()
        rows[kind] = dict(n=len(d), rate=len(d) / d.t_s.max(), cv_ia=ia.std() / ia.mean(), L=S.mean(), Lmed=S.median(),
                          cvS=S.std() / S.mean(), C=C.mean(), Cbar=p["Cbar"], alpha=p["alpha"], ae=p["alpha_eff"],
                          b=p["b"], v=p["v"], U=reg.loc[kind, "U"], D=reg.loc[kind, "D"], nbar=reg.loc[kind, "nbar"],
                          k1=int(reg.loc[kind, "k1"]), kB=int(reg.loc[kind, "kB"]), cap=reg.loc[kind, "cap_ratio"])
    for kind in rows:
        rows[kind]["tokshare"] = 100 * tok[kind] / sum(tok.values())
    r = rows
    L = [r"\begin{table}[!ht]", r"\centering", r"\caption{Calibration of the decoding model.}", r"\label{tab:calib}",
         r"\small", r"\begin{tabular}{lrr}", r"\toprule",
         r"\multicolumn{3}{l}{\emph{Panel A. Step-time coefficients (ms), common to both classes}}\\", r"\midrule",
         f"Fixed target time per step, $a$ & \\multicolumn{{2}}{{r}}{{{c['a']:.3f}}}\\\\",
         f"Fixed draft time per draft position, $d$ & \\multicolumn{{2}}{{r}}{{{c['d']:.3f}}}\\\\",
         f"Target arithmetic per verified token, $\\beta$ & \\multicolumn{{2}}{{r}}{{{c['beta']:.4f}}}\\\\",
         f"Target cache read per cached token, $\\kappa$ & \\multicolumn{{2}}{{r}}{{{sci(c['kap'], 2)}}}\\\\",
         f"Draft cache read per cached token, $\\kappa_d$ & \\multicolumn{{2}}{{r}}{{{sci(c['kapd'], 2)}}}\\\\",
         f"Draft arithmetic per draft token, $\\delta$ & \\multicolumn{{2}}{{r}}{{{c['dc']:.4f}}}\\\\",
         f"Verification overhead per draft position, $\\nu$ & \\multicolumn{{2}}{{r}}{{{c['nu']:.3f}}}\\\\",
         r"\midrule", r"\multicolumn{3}{l}{\emph{Panel B. Workload classes (Azure 2023 traces)}}\\", r"\midrule",
         r" & Code & Conversation\\", r"\midrule"]

    def row(label, key, fmt):
        return f"{label} & {fmt(r['code'][key])} & {fmt(r['conv'][key])}\\\\"
    L += [row("Requests", "n", lambda x: f"{x:,d}"),
          row("Share of output tokens (\\%)", "tokshare", lambda x: f"{x:.1f}"),
          row("Arrival rate in trace (per s)", "rate", lambda x: f"{x:.2f}"),
          row("Coefficient of variation of interarrival times", "cv_ia", lambda x: f"{x:.2f}"),
          row("Mean output length $L$ (tokens)", "L", lambda x: f"{x:.1f}"),
          row("Median output length (tokens)", "Lmed", lambda x: f"{x:.0f}"),
          row("Coefficient of variation of output length", "cvS", lambda x: f"{x:.2f}"),
          row("Mean prompt length (tokens)", "C", lambda x: f"{x:,.0f}"),
          row(r"Step-weighted mean cache length $\bar C$ (tokens)", "Cbar", lambda x: f"{x:,.0f}"),
          row(r"Acceptance rate $\alpha$", "alpha", lambda x: f"{x:.2f}"),
          row(r"Effective acceptance rate $\tilde\alpha=\alpha(1-1/L)$", "ae", lambda x: f"{x:.3f}"),
          row(r"Per-request cost $b=\beta+\kappa\bar C$ (ms)", "b", lambda x: f"{x:.4f}"),
          row(r"Per-position cost $v=\beta+\delta+\kappa_d\bar C+\nu$ (ms)", "v", lambda x: f"{x:.4f}"),
          row(r"$U=\tilde\alpha a-d$ (ms)", "U", lambda x: f"{x:.3f}"),
          row(r"$D=v-\tilde\alpha b$ (ms)", "D", lambda x: f"{x:.4f}"),
          row(r"Threshold $\bar n=U/D$", "nbar", lambda x: f"{x:,.0f}"),
          f"$k^*(1)$ and $k^*(B)$, $B=256$ & {r['code']['k1']} and {r['code']['kB']} & {r['conv']['k1']} and {r['conv']['kB']}\\\\",
          row(r"Capacity at the cap relative to no speculation", "cap", lambda x: f"{x:.3f}"),
          r"\bottomrule", r"\end{tabular}",
          notes(r"Panel A follows from a dense 8.03-billion-parameter target and a 1.24-billion-parameter draft on an accelerator with 3.35~TB/s memory bandwidth and 989~TFLOP/s dense 16-bit throughput, at 80\% bandwidth and 50\% compute efficiency; $\nu$ is the one free parameter (Section~\ref{sec:calib}). Code acceptance is inverted from \citet{Chen2023} and conversation acceptance taken from \citet{Leviathan2023}. Both classes are in regime~(i) of Theorem~\ref{thm:structure}; because the code threshold exceeds the cap, speculation raises the capacity of a full batch of code requests (Remark~\ref{rem:cap}).", "0.92"),
          r"\end{table}"]
    wr("tab1_calibration.tex", L)


# ---------------------------------------------------------------------------------------- Table 2
def table2():
    v = rd("validation_single.csv"); w = rd("validation_twoclass.csv")
    rhos = [0.2, 0.4, 0.6, 0.8]
    L = [r"\begin{table}[!ht]", r"\centering",
         r"\caption{Validation of the continuous-time models against step-level simulation: model mean response time (ms) and, in parentheses, the simulated value's deviation from it (\%).}",
         r"\label{tab:valid}", r"\small", r"\begin{tabular}{l" + "r" * len(rhos) + "}", r"\toprule",
         "Policy & " + " & ".join(f"$\\rho={x}$" for x in rhos) + r"\\"]
    name = {"AR": "No speculation", "k=1": "Static $k=1$", "k=2": "Static $k=2$", "k=3": "Static $k=3$", "k=4": "Static $k=4$",
            "state-dependent": "State-dependent $k^*(n)$"}
    for cls, lab, pols in [("conv", "A. Conversation class", ["AR", "k=1", "k=2", "state-dependent"]),
                           ("code", "B. Code class", ["AR", "k=2", "k=4", "state-dependent"])]:
        L += [r"\midrule", r"\multicolumn{" + str(1 + len(rhos)) + r"}{l}{\emph{Panel " + lab + r"}}\\", r"\midrule"]
        for p in pols:
            cells = []
            for rho in rhos:
                x = v[(v.cls == cls) & (v.rho == rho) & (v.policy == p)].iloc[0]
                if not np.isfinite(x.ET_exact_ms) or x.util_capped >= 1:
                    cells.append(f"overloaded ($u={x.util_capped:.2f}$)")
                else:
                    cells.append(f"{x.ET_exact_ms:,.0f} ({100*x.relerr:+.1f})")
            L.append(name[p] + " & " + " & ".join(cells) + r"\\")
    rh2 = [0.3, 0.5, 0.7]
    L += [r"\midrule", r"\multicolumn{" + str(1 + len(rhos)) + r"}{l}{\emph{Panel C. Two classes (Azure mix), capped Markov chain}}\\",
          r"\midrule", "Policy & " + " & ".join(f"$\\rho={x}$" for x in rh2) + r" & \\", r"\midrule"]
    nm2 = {"AR": "No speculation", "token": "Token weights", "completion": "Completion weights", "tpt": "Time-per-token weights"}
    for p in ["AR", "token", "completion", "tpt"]:
        cells = []
        for rho in rh2:
            x = w[(w.rho == rho) & (w.policy == p)].iloc[0]
            cells.append(f"{x.ET_exact_ms:,.0f} ({100*x.relerr:+.1f})")
        L.append(nm2[p] + " & " + " & ".join(cells) + r" & \\")
    L += [r"\bottomrule", r"\end{tabular}",
          notes(r"Poisson arrivals, geometric output lengths, cache lengths fixed at the class means, batch cap 256. Simulation: five replications of 150{,}000 requests (the first 10\% discarded); the half-widths of 95\% Student $t$ intervals ($t_{0.975,4}=2.776$) are at most 3.6\% of the simulated mean for single-class runs with $u<0.95$ and all two-class runs. The conversation case with $k=4$ at load 0.6 has $u=0.996$ and a relative half-width of 25.9\% (Tables~\ref{tab:ecvalid} and~\ref{tab:ecvalid2}). ``Overloaded'' marks static policies whose capped utilization $u=\lambda/\mu(B,k)$ is at least one. Load is relative to the no-speculation capacity of a full batch.", "0.92"),
          r"\end{table}"]
    wr("tab2_validation.tex", L)
    # full tables for the companion
    def head(cap, label):
        return [r"\begin{table}[!ht]", r"\centering", r"\caption{" + cap + "}", r"\label{" + label + "}",
                r"\footnotesize", r"\begin{tabular}{llrrrr}", r"\toprule",
                r"Load & Policy & Capped utilization & Model & Simulation & Deviation (\%)\\", r"\midrule"]
    out = []
    for cls, cap, label in [("conv", "Validation details, conversation class: model and simulated mean response times (ms) with 95\\% confidence half-widths.", "tab:ecvalid"),
                            ("code", "Validation details, code class, and two classes (Azure mix).", "tab:ecvalid2")]:
        L = head(cap, label)
        for rho in sorted(v.rho.unique()):
            for _, x in v[(v.cls == cls) & (v.rho == rho)].iterrows():
                mdl = f"{x.ET_exact_ms:,.0f}" if np.isfinite(x.ET_exact_ms) else r"$\infty$"
                dev = f"{100*x.relerr:+.2f}" if np.isfinite(x.relerr) else "--"
                L.append(f"{rho:.1f} & {name.get(x.policy, x.policy)} & {x.util_capped:.3f} & {mdl} & {x.ET_sim_ms:,.0f} $\\pm$ {x.ci95:,.0f} & {dev}\\\\")
            L.append(r"\addlinespace")
        if cls == "code":
            L += [r"\midrule", r"\multicolumn{6}{l}{\emph{Two classes (Azure mix)}}\\", r"\midrule"]
            for rho in rh2:
                for _, x in w[w.rho == rho].iterrows():
                    nm = {"AR": "No speculation", "token": "Token weights", "completion": "Completion weights", "work": "Work weights",
                          "tpt": "Time-per-token weights", "common": "Common depth"}[x.policy]
                    L.append(f"{rho:.1f} & {nm} & -- & {x.ET_exact_ms:,.0f} & {x.ET_sim_ms:,.0f} $\\pm$ {x.ci95:,.0f} & {100*x.relerr:+.2f}\\\\")
                L.append(r"\addlinespace")
        if L[-1] == r"\addlinespace":
            L = L[:-1]
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        out += L
    wr("tabEC_validation.tex", out)


# ---------------------------------------------------------------------------------------- Table 3
POLNAME = {"AR": "No speculation", "best common static": "Best static depth, common",
           "best per-class static": "Best static depths, per class", "common": "Common depth (online)",
           "best common-depth (MDP)": "Best common-depth policy", "token": "Token weights",
           "completion": "Completion weights", "work": "Work weights",
           "tpt": "Time-per-token weights", "MDP optimum": "Optimal policy"}


def table3():
    t = rd("twoclass_azure.csv"); dg = rd("twoclass_azure_diag.csv").set_index("rho")
    rhos = sorted(t.rho.unique())
    order = ["AR", "best common static", "best per-class static", "common", "best common-depth (MDP)", "token",
             "completion", "work", "tpt", "MDP optimum"]
    L = [r"\begin{table}[!ht]", r"\centering",
         r"\caption{Two classes calibrated to the Azure code and conversation traffic: mean response time (ms) and, in parentheses, gap to the optimal policy (\%).}",
         r"\label{tab:twoclass}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l" + "r" * len(rhos) + "}",
         r"\toprule", "Policy & " + " & ".join(f"$\\rho={x}$" for x in rhos) + r"\\", r"\midrule"]
    for p in order:
        cells = []
        for rho in rhos:
            x = t[(t.rho == rho) & (t.policy == p)]
            if len(x) == 0:
                cells.append("--"); continue
            x = x.iloc[0]
            if x.edge > 1e-6 or not np.isfinite(x.ET):
                cells.append("unstable"); continue
            if p == "MDP optimum":
                cells.append(f"{x.ET:,.0f}")
            else:
                g = x.gap_pct
                cells.append(f"{x.ET:,.0f} (" + ("0.000" if abs(g) < 5e-4 else f"{g:.3f}" if g < 0.1 else f"{g:.2f}" if g < 10 else f"{g:.1f}") + ")")
        L.append(POLNAME[p] + " & " + " & ".join(cells) + r"\\")
    L += [r"\midrule", r"\multicolumn{" + str(1 + len(rhos)) + r"}{l}{\emph{By class, time-per-token weights / completion weights (ms)}}\\"]
    for col, nm in [("ET_code", "Code requests"), ("ET_conv", "Conversation requests")]:
        cells = []
        for rho in rhos:
            a_ = t[(t.rho == rho) & (t.policy == "tpt")][col].iloc[0]; bb_ = t[(t.rho == rho) & (t.policy == "completion")]
            b_s = f"{bb_[col].iloc[0]:,.0f}" if bb_.edge.iloc[0] <= 1e-6 else "--"
            cells.append(f"{a_:,.0f} / {b_s}")
        L.append(nm + " & " + " & ".join(cells) + r"\\")
    def kcom(r_):
        return str(int(dg.loc[r_, "best_common_static_k"]))
    def kpc(r_):
        s_ = str(dg.loc[r_, "best_perclass_static"]).strip("[]").replace(" ", "")
        return f"({s_})" if s_ and s_ != "nan" else "--"
    L += [r"\midrule", "Best static depths (common; per class) & " + " & ".join(f"{kcom(r_)}; {kpc(r_)}" for r_ in rhos) + r"\\",
          "States in the truncated grid & " + " & ".join(f"{int(dg.loc[r_,'states']):,}" for r_ in rhos) + r"\\",
          r"\bottomrule", r"\end{tabular}",
          notes(r"Capped Markov decision process ($B=256$; batch composition above the cap proportional to the numbers present), effective acceptance rates, draft lengths $0,\dots,6$. Weights: token $w_j=1$, completion $w_j=1/L_j$, work $w_j=b_j^{\mathrm{eff}}$, time per token $w_j=c_j(M)$ of \eqref{eq:tpt}. Load $\rho=\sum_j\lambda_jL_j(b_j+a/B)$. Policy iteration minimizes the mean number in the system. Bellman bounds certify this objective (Table~\ref{tab:ecdiag}). Static benchmarks minimize average queue length among depths with boundary mass below $10^{-8}$ (per-class pairs through $\rho=0.7$); ``unstable'' marks rules whose stationary mass at the grid boundary exceeds $10^{-6}$, which indicates that the rule is unstable or too close to its stability limit for the truncated model to resolve; 0.000 denotes a gap below 0.0005\%.", "0.95"),
          r"\end{table}"]
    wr("tab3_twoclass.tex", L)

    # companion: certificates and diagnostics
    L = [r"\begin{table}[!ht]", r"\centering", r"\caption{Azure two-class model: numerical certificates and policy diagnostics.}",
         r"\label{tab:ecdiag}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l" + "r" * len(rhos) + "}", r"\toprule",
         "Quantity & " + " & ".join(f"$\\rho={x}$" for x in rhos) + r"\\", r"\midrule"]

    def drow(label, fn):
        return label + " & " + " & ".join(fn(dg.loc[r_]) for r_ in rhos) + r"\\"
    L += [drow("Grid $N_1\\times N_2$", lambda x: f"{int(x.N1)}$\\times${int(x.N2)}"),
          drow("Policy iterations, unrestricted / common depth", lambda x: f"{int(x.PI_iters)} / {int(x.common_PI_iters)}"),
          drow("Largest Poisson-equation residual", lambda x: sci(x.PI_residual, 1)),
          drow("Relative width of Bellman bounds on $g^*$", lambda x: sci((x.bellman_hi-x.bellman_lo)/x.g_opt, 1)),
          "Largest retained boundary mass & " + " & ".join(sci(t[(t.rho == r_) & (t.edge <= 1e-6)].edge.max(), 0) for r_ in rhos) + r"\\",
          drow("Change of optimum on a 25\\% larger grid (\\%)", lambda x: sci(100*abs(x.ET_opt_largergrid/(t[(t.rho==x.name)&(t.policy=='MDP optimum')].ET.iloc[0])-1), 0)),
          r"\midrule", r"\multicolumn{" + str(1 + len(rhos)) + r"}{l}{\emph{Depths, weighted by each policy's stationary law}}\\",
          drow("Optimal: share with unequal depths", lambda x: f"{x.opt_p_unequal_mixed:.3f}"),
          drow("Time per token: share with unequal depths", lambda x: f"{x.tpt_p_unequal_mixed:.3f}"),
          drow("Completion: mean depth, code", lambda x: f"{x.completion_mean_k1:.2f}"),
          drow("Completion: mean depth, conversation", lambda x: f"{x.completion_mean_k2:.2f}"),
          drow("Completion: share with conversation depth 0", lambda x: f"{x.completion_p_conv_zero_mixed:.3f}"),
          drow("\\quad same, share of grid states", lambda x: f"{x.completion_grid_share_conv_zero_mixed:.3f}"),
          drow("Completion: share with code depth $\\ge5$", lambda x: f"{x.completion_p_code_ge5_mixed:.3f}"),
          drow("Completion: share of loss from batches $\\ge90$", lambda x: f"{x.completion_loss_share_heavy:.2f}"),
          r"\midrule", r"\multicolumn{" + str(1 + len(rhos)) + r"}{l}{\emph{Weight per remaining token, conversation relative to code}}\\",
          drow("Optimal marginal values, 5th percentile", lambda x: f"{x.opt_ratio_p05:.2f}"),
          drow("Optimal marginal values, median", lambda x: f"{x.opt_ratio_p50:.2f}"),
          drow("Optimal marginal values, 95th percentile", lambda x: f"{x.opt_ratio_p95:.2f}"),
          drow("Time-per-token weights (median)", lambda x: f"{x.tpt_ratio_p50:.2f}"),
          drow("Work weights", lambda x: f"{x.work_ratio:.2f}"),
          drow("Token weights", lambda x: "1"),
          drow("Completion weights", lambda x: f"{CFG.class_params(0.05)[1]['code']['L']/CFG.class_params(0.05)[1]['conv']['L']:.2f}"),
          r"\bottomrule", r"\end{tabular}",
          notes(r"Shares condition on both classes being present under each policy. The two completion-weight shares are separate. Mean depths condition on the corresponding class being present. Bellman bounds: $\min_{\bm n}B_h(\bm n)\le g^*\le\max_{\bm n}B_h(\bm n)$ for the relative value $h$ of the returned policy (Section~\ref{ec:mdp}). Marginal values are $[h(\bm n)-h(\bm n-\bm e_j)]/L_j$, with ratios weighted by the optimal stationary law on mixed states with positive code marginal value; the time-per-token weight median is weighted over all states under the optimal stationary law. ``Loss'' is the performance-difference decomposition of $g_\pi-g^*$; batches of at least 90 requests are those at or beyond the conversation threshold $\bar n$.", "0.95"),
          r"\end{table}"]
    wr("tabEC_mdpdiag.tex", L)


# ---------------------------------------------------------------------------------------- Table 4
def table4():
    f = rd("factorial.csv")
    designs = list(dict.fromkeys(f.design))
    cols = [("AR", "No draft"), ("common", "Common"), ("common_MDP", "Best common"), ("token", "Token"),
            ("completion", "Completion"), ("work", "Work"), ("tpt", "Time/token")]
    L = [r"\begin{table}[!ht]", r"\centering",
         r"\caption{Which weights? Gaps to the optimal policy (\%) in two-class designs that separate acceptance, length and cache cost.}",
         r"\label{tab:factorial}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrr" + "r" * len(cols) + "}", r"\toprule",
         r" & $\rho$ & Optimum (ms) & " + " & ".join(c_[1] for c_ in cols) + r"\\", r"\midrule"]
    for i, dz in enumerate(designs):
        if i > 0:
            L.append(r"\addlinespace")
        L.append(r"\multicolumn{" + str(3 + len(cols)) + r"}{l}{\emph{" + dz + r"}}\\")
        for _, x in f[f.design == dz].sort_values("rho").iterrows():
            cells = []
            for key, _ in cols:
                g = x["common_MDP_gap"] if key == "common_MDP" else x[key + "_gap"]
                cells.append(pct(g, 2, tiny=5e-3) if np.isfinite(g) else "unst.")
            L.append(f"\\quad & {x.rho:.1f} & {x.MDP:,.0f} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}",
          notes(r"Capped average-cost MDPs ($B=256$) except the stylized design (uncapped, $a=1$, $d=0.1$). Gaps use the mean number in the system and agree with response-time gaps to the precision shown. Equal work means equal $\lambda_j L_j b_j$ across classes. Designs: \emph{Acceptance}: equal lengths and costs (conversation values), acceptance rates as stated, equal arrival rates. \emph{Easy class longer/shorter}: acceptance 0.9 and 0.3 with output lengths 211.1 and 140 tokens, assigned to the easy class or to the hard one. \emph{Length only}: code and conversation lengths, equal acceptance 0.71 and costs, equal work shares. \emph{Code and conversation, equal work}: the calibrated classes with equal work shares. \emph{Long and short prompts}: conversation requests with prompts of at least 2,048 and below 256 tokens (trace proportions, or equal work). \emph{Stylized}: lengths 20 and 80, $b=(4,1)$, $v=(3.3,0.9)$, acceptance 0.8. ``Common'': one depth per step chosen online for the batch's token throughput; ``Best common'': best policy restricted to equal depths. Entries below 0.005 are shown as 0.00.", "0.97"),
          r"\end{table}"]
    wr("tab4_factorial.tex", L)


# ---------------------------------------------------------------------------------------- Table 5
def agg(df, col, keys=("rho", "policy")):
    g = df.groupby(list(keys))[col]
    mu = g.mean(); sd = g.std(ddof=1).fillna(0); n = g.count()
    return mu, tdist.ppf(0.975, np.maximum(n - 1, 1)) * sd / np.sqrt(n)


def table5():
    a = rd("trace_single_conv_raw.csv"); b = rd("trace_twoclass_raw.csv")
    rhos = [0.3, 0.5, 0.7, 0.8, 0.9]
    mu, _ = agg(a, "mean")
    bestk = a[a.policy == "best static (hindsight)"].groupby("rho").static_k.first()
    L = [r"\begin{table}[!ht]", r"\centering", r"\caption{Trace-driven simulation with the Azure 2023 arrivals and request lengths: response times (ms).}",
         r"\label{tab:trace}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l" + "r" * len(rhos) + "}", r"\toprule",
         r"\multicolumn{" + str(1 + len(rhos)) + r"}{l}{\emph{Panel A. Conversation trace alone: mean}}\\", r"\midrule",
         "Policy & " + " & ".join(f"$\\rho={x}$" for x in rhos) + r"\\", r"\midrule"]
    lab = {"AR": "No speculation", "static k=1": "Static $k=1$", "static k=2": "Static $k=2$", "static k=3": "Static $k=3$",
           "best static (hindsight)": "Best static (hindsight)", "state-dependent": "State-dependent $k^*(n)$"}
    for p in ["AR", "static k=1", "static k=2", "static k=3", "best static (hindsight)", "state-dependent"]:
        cells = []
        for r_ in rhos:
            x = mu[(r_, p)]
            s_ = f"{x:,.0f}" if x < 1e5 else f"{x/1e3:,.0f}k"
            if p == "best static (hindsight)":
                s_ = f"$k={int(bestk[r_])}$: " + s_
            cells.append(s_)
        L.append(lab[p] + " & " + " & ".join(cells) + r"\\")
    mu, ci = agg(b, "mean"); p99, _ = agg(b, "p99")
    alloc = b[b.policy == "best static (hindsight)"].groupby("rho").static_alloc.first()
    pols = ["AR", "best static (hindsight)", "common depth", "token", "completion", "work", "time per token"]
    lab2 = {"AR": "No speculation", "best static (hindsight)": "Best static (hindsight)", "common depth": "Common depth",
            "token": "Token weights", "completion": "Completion weights", "work": "Work weights", "time per token": "Time-per-token weights"}
    L += [r"\midrule", r"\multicolumn{" + str(1 + len(rhos)) + r"}{l}{\emph{Panel B. Code and conversation traces merged: mean (95\% half-width)}}\\", r"\midrule"]
    for p in pols:
        cells = []
        for r_ in rhos:
            s_ = f"{mu[(r_, p)]:,.0f} ({ci[(r_, p)]:.1f})"
            if p == "best static (hindsight)":
                s_ = f"{alloc[r_]}: {mu[(r_, p)]:,.0f}"
            cells.append(s_)
        L.append(lab2[p] + " & " + " & ".join(cells) + r"\\")
    L += [r"\midrule", r"\multicolumn{" + str(1 + len(rhos)) + r"}{l}{\emph{Panel C. Merged traces: 99th percentile}}\\", r"\midrule"]
    for p in ["AR", "best static (hindsight)", "token", "completion", "time per token"]:
        L.append(lab2[p] + " & " + " & ".join(f"{p99[(r_, p)]:,.0f}" for r_ in rhos) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}",
          notes(r"Each request keeps its own prompt and output length; arrival times keep the trace's order and burstiness and are rescaled to the load $\rho$ (fraction of the no-speculation capacity of a full batch). Batch cap 256, draft lengths $0,\dots,6$. Best static depths are selected over all 7 single-class depths in Panel A and all $7\times7$ pairs (code, conversation) in Panel B on three independent replications and evaluated, like every other policy, on ten independent replications; the first 10\% of requests are discarded as warm-up. No-speculation runs are deterministic. In Panel A, `k' denotes thousands.", "0.97"),
          r"\end{table}"]
    wr("tab6_trace.tex", L)


# ---------------------------------------------------------------------------------------- Table 6
def table6():
    s = rd("stability_context_mix.csv"); p = rd("stability_example_paths.csv")
    f = pd.read_csv(os.path.join(OUT, "stability_example_facts.csv"), index_col=0).iloc[:, 0]
    rules = ["AR", "common depth", "token", "work", "time per token"]
    lab = {"AR": "No speculation", "common depth": "Common depth", "token": "Token weights", "work": "Work weights",
           "time per token": "Time-per-token weights"}
    g = s.groupby(["rho", "rule"])[["mean", "drift_ratio", "mean_batch"]].mean()
    rhos = sorted(s.rho.unique())
    L = [r"\begin{table}[!ht]", r"\centering", r"\caption{Token weights can destabilize the server.}", r"\label{tab:stability}",
         r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l" + "rrr" * len(rhos) + "}", r"\toprule",
         r"\multicolumn{" + str(1 + 3 * len(rhos)) + r"}{l}{\emph{Panel A. Long and short prompts, step-level simulation with batch cap 256}}\\", r"\midrule",
         " & " + " & ".join(r"\multicolumn{3}{c}{$\rho=" + f"{x}" + "$}" for x in rhos) + r"\\",
         " ".join(r"\cmidrule(lr){" + f"{2+3*i}-{4+3*i}" + "}" for i in range(len(rhos))),
         "Policy & " + " & ".join(["Mean (ms) & Batch & Drift"] * len(rhos)) + r"\\", r"\midrule"]
    for r_ in rules:
        cells = []
        for x in rhos:
            m = g.loc[(x, r_)]
            mean_s = f"{m['mean']:,.0f}" if m["mean"] < 1e5 else f"{m['mean']/1e3:,.0f}k"
            cells.append(f"{mean_s} & {m.mean_batch:.0f} & {m.drift_ratio:.2f}")
        L.append(lab[r_] + " & " + " & ".join(cells) + r"\\")
    end = p[p.t_ms == p.t_ms.max()].groupby("rule")[["n1", "n2"]].mean()
    L += [r"\midrule", r"\multicolumn{" + str(1 + 3 * len(rhos)) + r"}{l}{\emph{Panel B. Example of Proposition~\ref{prop:unstable}: requests in system after $4\times10^8$ ms (mean of three paths)}}\\", r"\midrule",
          r" & \multicolumn{3}{l}{Class 1} & \multicolumn{3}{l}{Class 2} & \multicolumn{3}{l}{Class-1 share}\\", r"\midrule"]
    for r_, nm in [("token", "Token weights"), ("AR", "No speculation"), ("work", "Work weights"), ("tpt", "Time-per-token weights")]:
        n1, n2 = end.loc[r_, "n1"], end.loc[r_, "n2"]
        L.append(f"{nm} & \\multicolumn{{3}}{{l}}{{{n1:,.0f}}} & \\multicolumn{{3}}{{l}}{{{n2:,.0f}}} & \\multicolumn{{3}}{{l}}{{{n1/(n1+n2):.3f}}}\\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          notes(r"Panel A: conversation requests (geometric lengths with mean 200, acceptance 0.71) in two classes with cache lengths 8,000 (30\% of arrivals) and 500 tokens, Poisson arrivals, three replications of 120{,}000 requests. The long-prompt class has $D<0$ and $b^{\mathrm{eff}}=0.84\,b$; the short-prompt class has $D>0$. ``Batch'': mean batch size (the cap is 256). ``Drift'': mean response time of the last quarter of requests divided by that of the second quarter; values near one indicate a stationary run. Panel B: exact simulation of the Markov chain of Proposition~\ref{prop:unstable} from the empty state; the fluid analysis predicts growth along the ray with class-1 share $f^*=" + f"{f['f_star']:.3f}" + r"$. In this example the work-weighted and time-per-token rules never speculate and coincide with no speculation.", "0.97"),
          r"\end{table}"]
    wr("tab5_stability.tex", L)

    L = [r"\begin{table}[!ht]", r"\centering", r"\caption{Quantities in the proof of Proposition~\ref{prop:unstable}.}", r"\label{tab:ecstab}",
         r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lr}", r"\toprule", r"Quantity & Value\\", r"\midrule",
         r"\multicolumn{2}{l}{\emph{Panel A: Exact parameters and certified analytical bounds used in the proof}}\\",
         f"Effective acceptance rates $\\tilde\\alpha_1,\\tilde\\alpha_2$ & $399/800={f['alpha_eff_1']:.5f}$, $99/200={f['alpha_eff_2']:.5f}$\\\\",
         f"Base and effective loads $\\rho_\\infty$, $\\rho_{{\\mathrm{{eff}}}}$ & {f['rho_base']:.2f}, {f['rho_eff']:.2f}\\\\",
         f"Index of class 2 under token weights, $\\tilde\\alpha_2/v_2$ & {f['index_token_2']:.5f}\\\\",
         f"Class 1 speculates iff $x\\ge1,\\,401x<399+796y$ (asymp.\\ share) & $796/1197$ ($\\approx {f['token_region_f']:.4f}$)\\\\",
         r"Positive-drift band $(f_{\mathrm{lo}},f_{\mathrm{hi}})$ & $(704/1952,\; 640/1519)$\\",
         r"Attracting ray $f^*=(\sqrt{3{,}225{,}505}-1455)/866$ & $\in(0.393728750265,\;0.393728750266)$\\",
         r"Half-width $\delta$ of the barrier band $[f_-,f_+]$ & 0.0069\\",
         r"Analytical lower bounds: $q_1(f_+)$, $q_2(f_-)$, $g_3$ & $3.07\times 10^{-5}$, $4.94\times 10^{-5}$, $8.0\times 10^{-5}$\\",
         r"Analytical lower bound: $\min_{[f_-,f^*]}g_1=\min_{[f^*,f_+]}g_2$ & $7.1\times 10^{-7}$ (both halves)\\",
         r"\midrule",
         r"\multicolumn{2}{l}{\emph{Panel B: Illustrative estimates on a 200{,}001-point uniform grid (not used as proof bounds)}}\\",
         f"Grid band $[f_{{\\mathrm{{lo}}}},f_{{\\mathrm{{hi}}}}]$ & [{f['band_lo']:.4f}, {f['band_hi']:.4f}]\\\\",
         f"Grid center, half-width, and growth rate at the center (per ms) & {f['f_star']:.8f}, {f['delta']:.8f}, {sci(f['growth_rate_along_ray'], 3)}\\\\",
         f"Grid $\\min q_1$, $\\min q_2$ on $[f_-,f_+]$ & {sci(f['min_qx_band'], 3)}, {sci(f['min_qy_band'], 3)}\\\\",
         f"Grid $\\min g_1$ on $[f_-,f^*]$, $\\min g_2$ on $[f^*,f_+]$ & {sci(f['min_qu1_lower_half'], 3)}, {sci(f['min_qu2_upper_half'], 3)}\\\\",
         r"\bottomrule",
         r"\end{tabular}",
         notes(r"Panel~A lists exact parameter values, the strict finite-state speculation region for class~1 (taking shallow depth on ties; any tie-breaking rule agrees throughout the barrier band because $f_+<796/1197$), and analytical lower bounds certified by monotonicity and rational evaluation at the enclosure for $f^*$. Panel~B uses the center and half-width estimated in the numerical scan to define its two half-intervals. Its grid minima are illustrative and do not establish the continuous bounds in Panel~A.", "0.92"),
         r"\end{table}"]
    wr("tabEC_stability.tex", L)


# ---------------------------------------------------------------------------------------- companion tables
def table_sens():
    s = rd("sensitivity_single_conv.csv")
    reg = {"always speculate": "(ii)", "speculate iff n < U/D": "(i)", "never speculate": "(iii)", "speculate iff n > U/D": "(iv)"}
    L = [r"\begin{table}[!ht]", r"\centering",
         r"\caption{Single-class sensitivity (conversation costs and lengths) to the verification overhead $\nu$, the acceptance rate $\alpha$ and the drafting cost $d$.}",
         r"\label{tab:sens}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{rrrlrrrrrrrr}", r"\toprule",
         r" & & & & & & & \multicolumn{3}{c}{Gain over no draft (\%)} & \multicolumn{2}{c}{Gain over best static (\%)}\\",
         r"\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
         r"$\nu$ & $\alpha$ & $d$ & Regime & $\bar n$ & $k^*(1)$ & Capacity ratio & $\rho=0.3$ & $\rho=0.6$ & $\rho=0.9$ & $\rho=0.3$ & $\rho=0.6$\\", r"\midrule"]
    for _, r_ in s.iterrows():
        nb = r"$\infty$" if not np.isfinite(float(r_.nbar)) else f"{float(r_.nbar):,.0f}"
        L.append(f"{r_.nu:.3f} & {r_.alpha:.2f} & {r_.d:.2f} & {reg[r_.regime]} & {nb} & {int(r_.k1)} & {r_.cap_ratio:.3f} & {r_['gainAR_0.3']:.1f} & {r_['gainAR_0.6']:.1f} & {r_['gainAR_0.9']:.1f} & {r_['gainBS_0.3']:.2f} & {r_['gainBS_0.6']:.2f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          notes(r"Exact capped birth--death computations ($B=256$) with effective acceptance $\tilde\alpha=\alpha(1-1/L)$, $L=211$. Capacity ratio: capacity of a full batch under $k^*$ relative to no speculation (Remark~\ref{rem:cap}). The best static policy is chosen separately for each load among $k=0,\dots,6$. The baseline is $\nu=0.05$, $\alpha=0.71$, $d=0.93$.", "0.97"),
          r"\end{table}"]
    wr("tabEC_sensitivity.tex", L)


def table_trace_robust():
    w = rd("trace_windows.csv"); e = rd("trace_even_arrivals.csv"); pz = rd("trace_poisson_arrivals.csv")
    gw = w.groupby(["rho", "window", "policy"])["mean"].mean()
    L = [r"\begin{table}[!ht]", r"\centering", r"\caption{Merged traces: where the gain over the best static depths comes from (mean response time, ms).}",
         r"\label{tab:ecwindows}", r"\footnotesize", r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Load & Arrivals or window & Best static & Token & Time per token & Completion\\", r"\midrule"]
    for rho in [0.5, 0.7]:
        first = True
        for win in sorted(w.window.unique()):
            cells = [gw[(rho, win, p)] for p in ["best static (hindsight)", "token", "time per token", "completion"]]
            L.append((f"{rho:.1f}" if first else "") + f" & Trace, sixth {win} & " + " & ".join(f"{x:,.0f}" for x in cells) + r"\\")
            first = False
        for nm, df in [("Evenly spaced by count", e), ("Poisson, random order", pz)]:
            g = df[df.rho == rho].groupby("policy")["mean"].mean()
            cm = f"{g['completion']:,.0f}" if "completion" in g else "--"
            L.append(f" & {nm} & {g['best static (hindsight)']:,.0f} & {g['token']:,.0f} & {g['time per token']:,.0f} & {cm}\\\\")
        L.append(r"\addlinespace")
    L = L[:-1]
    L += [r"\bottomrule", r"\end{tabular}",
          notes(r"Windows: the trace's horizon split into six equal periods by arrival time, averaging over all requests in each sixth without warm-up removal; the best static depths are those selected for the whole trace. Evenly spaced: the trace's requests in arrival order with equal interarrival times (first 10\% discarded), which spreads out code bursts and concentrates conversation work. Poisson: a single shuffled permutation of requests with uniform arrival times over the same horizon (first 10\% discarded); the best static depths are re-selected for each arrival process. Ten evaluation replications.", "0.95"),
          r"\end{table}"]
    wr("tabEC_windows.tex", L)


def table_trace_classes():
    pc = rd("trace_prompt_classes.csv"); am = rd("trace_acceptance_mix_raw.csv")
    pols = ["AR", "common depth", "token", "completion", "work", "time per token"]
    head = ["No draft", "Common", "Token", "Completion", "Work", "Time/token"]
    L = [r"\begin{table}[!ht]", r"\centering", r"\caption{Trace-driven robustness: classes defined by prompt length and by acceptance (mean response time, ms).}",
         r"\label{tab:ecclasses}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llr" + "r" * len(pols) + "}", r"\toprule",
         r"Classes & Acceptance & $\rho$ & " + " & ".join(head) + r"\\", r"\midrule"]
    g = pc.groupby(["mix", "rho", "policy"])["mean"].mean()
    for mix, nm in [("extreme prompts", "Prompts $\\ge$2,048 vs.\\ $<$256"), ("all prompts, three classes", "Three prompt classes")]:
        first = True
        for rho in sorted(pc[pc.mix == mix].rho.unique()):
            cells = [g.get((mix, rho, p), np.nan) for p in pols]
            L.append((nm if first else "") + (" & 0.71" if first else " & ") + f" & {rho:.1f} & " + " & ".join(ms(x) for x in cells) + r"\\")
            first = False
        L.append(r"\addlinespace")
    g = am.groupby(["mix", "alpha_lo", "rho", "policy"])["mean"].mean()
    for mix, nm in [("random halves", "Random split"), ("easy class longer", "Easy class longer"), ("easy class shorter", "Easy class shorter")]:
        for alo in sorted(am[am.mix == mix].alpha_lo.unique(), reverse=True):
            first = True
            for rho in sorted(am[(am.mix == mix) & (am.alpha_lo == alo)].rho.unique()):
                cells = [g.get((mix, alo, rho, p), np.nan) for p in pols]
                cells = [ms(x) if np.isfinite(x) else "--" for x in cells]
                L.append((nm if first else "") + (f" & 0.9/{alo:.1f}" if first else " & ") + f" & {rho:.1f} & " + " & ".join(cells) + r"\\")
                first = False
            L.append(r"\addlinespace")
    L = L[:-1]
    L += [r"\bottomrule", r"\end{tabular}",
          notes(r"Conversation trace with its own lengths and arrival times. Prompt classes: requests with prompts of at least 2,048 tokens versus below 256 (the rest removed), or all requests in three classes. Acceptance mixes: requests are assigned independently to either class with probability 0.5, or split at the median output length (above 129 versus at most 129 tokens). The easy class has acceptance 0.9. Dashes indicate that completion weights were not evaluated for the random split. Ten evaluation replications for prompt classes, five for acceptance mixes.", "0.97"),
          r"\end{table}"]
    wr("tabEC_classes.tex", L)


def table_sweeps():
    h = rd("trace_twoclass_heterogeneity_raw.csv"); cs = rd("trace_cost_sensitivity.csv")
    out = []
    parts = [(h, ["alpha_code", "alpha_conv"], "Merged traces across acceptance rates: excess mean response time over the time-per-token rule (\\%).",
              "tab:ecsweeps", lambda k: f"$\\alpha$ = {k[0]:.2f} (code), {k[1]:.2f} (conv.)",
              r"Merged code and conversation traces with the baseline costs, five evaluation replications. Negative entries mean that the rule beat the time-per-token rule."),
             (cs, ["nu", "dscale"], "Merged traces across cost parameters: excess mean response time over the time-per-token rule (\\%).",
              "tab:eccosts", lambda k: f"$\\nu$ = {k[0]:.3f} ms, $d\\times{k[1]:g}$",
              r"Merged code and conversation traces at the baseline acceptance rates; verification overhead $\nu$ and drafting cost $d$ (scaled by 0.25 or 1) varied; five evaluation replications. Negative entries mean that the rule beat the time-per-token rule.")]
    for df, keys, cap, label, fmt, note in parts:
        L = [r"\begin{table}[!ht]", r"\centering", r"\caption{" + cap + "}", r"\label{" + label + "}", r"\footnotesize",
             r"\begin{tabular}{llrrrr}", r"\toprule", r"Setting & $\rho$ & No draft & Common & Token & Completion\\", r"\midrule"]
        G = df.groupby(keys + ["rho", "policy"])["mean"].mean().unstack("policy")
        for k, sub in G.groupby(level=[0, 1]):
            first = True
            for rho in sub.index.get_level_values(2):
                x = sub.loc[(k[0], k[1], rho)]; base = x["time per token"]
                vals = [100 * (x[p] / base - 1) for p in ["AR", "common depth", "token", "completion"]]
                L.append((fmt(k) if first else "") + f" & {rho:.1f} & " + " & ".join(f"{(0.0 if abs(v_) < 5e-3 else v_):.2f}" for v_ in vals) + r"\\")
                first = False
            L.append(r"\addlinespace")
        L = L[:-1]
        L += [r"\bottomrule", r"\end{tabular}", notes(note, "0.85"), r"\end{table}"]
        out += L
    wr("tabEC_sweeps.tex", out)


if __name__ == "__main__":
    table1(); table2(); table3(); table4(); table5(); table6()
    table_sens(); table_trace_robust(); table_trace_classes(); table_sweeps()
    print("tables written to", os.path.abspath(TAB))
