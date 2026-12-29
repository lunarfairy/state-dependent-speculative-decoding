"""Figures 1-5 of the paper (6.5-inch text width). Run after the experiment scripts.

Each function returns (fig, axes).  make_figures.py sets the style, adds panel letters and saves PNG files.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as CFG

OUT = os.path.join(CFG.HERE, "..", "output")
SEQ = ListedColormap(["#ffffff", "#e6e6e6", "#cccccc", "#a6a6a6", "#808080", "#595959", "#2e2e2e"])
# Shades of gray (the journal prints in black and white); series also differ by line style and marker.
INK, GREY, BLUE, ORANGE, RED = "#000000", "#a0a0a0", "#000000", "#5a5a5a", "#787878"


def fig_regimes():
    """(a) k*(n) for the conversation costs as the acceptance rate varies; (b) k*(n) for the two classes."""
    z = np.load(os.path.join(OUT, "regime_map_conv.npz"))
    alphas, ns, kmap, nbar = z["alphas"], z["ns"], z["kmap"], z["nbar"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]), layout="constrained")
    norm = BoundaryNorm(np.arange(-0.5, 7.5, 1), SEQ.N)
    im = ax1.pcolormesh(ns, alphas, kmap, cmap=SEQ, norm=norm, shading="nearest", rasterized=True)
    ok = np.isfinite(nbar) & (nbar <= ns.max())
    ax1.plot(nbar[ok], alphas[ok], color=INK, lw=1.2, ls="--", label=r"Threshold $\bar n$")
    ax1.legend(loc="lower right", fontsize=8, handlelength=2.2)
    ax1.set_xlabel("Batch size $n$ (requests)")
    ax1.set_ylabel(r"Acceptance rate $\alpha$")
    cb = fig.colorbar(im, ax=ax1, ticks=range(7), pad=0.02, fraction=0.05)
    cb.set_label("Optimal draft length $k^*(n)$")
    cb.outline.set_linewidth(0.5)
    k_code = np.load(os.path.join(OUT, "kstar_code.npy")); k_conv = np.load(os.path.join(OUT, "kstar_conv.npy"))
    n = np.arange(1, CFG.B_CAP + 1)
    ax2.step(n, k_code[1:], where="post", color=BLUE, lw=1.4, label=r"Code ($\alpha=0.85$)")
    ax2.step(n, k_conv[1:], where="post", color=ORANGE, lw=1.4, ls="--", label=r"Conversation ($\alpha=0.71$)")
    ax2.set_xscale("log")
    ax2.set_xticks([1, 2, 5, 10, 20, 50, 100, 256]); ax2.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "256"])
    ax2.set_yticks(range(0, 7))
    ax2.set_xlabel("Batch size $n$ (requests, log scale)")
    ax2.set_ylabel("Optimal draft length $k^*(n)$")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.set_ylim(-0.3, 6.5); ax2.set_xlim(0.9, 290)
    return fig, (ax1, ax2)


def fig_single():
    df = pd.read_csv(os.path.join(OUT, "single_conv_load_curves.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained")
    styles = [("static_k0", "No speculation", GREY, "-", "o"),
              ("static_k1", "Static $k=1$", "#4d4d4d", "--", None),
              ("static_k2", r"Static $k=2$ (best at $\rho=0.3$)", ORANGE, ":", "^"),
              ("static_k3", "Static $k=3$", "#5a5a5a", "-.", None),
              ("dynamic", "State-dependent $k^*(n)$", BLUE, "-", "s")]
    for col, lab, colr, ls, mk in styles:
        y = df[col].values / 1e3
        ax1.plot(df.rho, np.where(np.isfinite(y), y, np.nan), color=colr, ls=ls, lw=1.6 if col == "dynamic" else 1.1,
                 marker=mk, ms=3, label=lab, zorder=3 if col == "dynamic" else 2)
    ax1.set_ylim(0, 6.5); ax1.set_xlim(0, 1)
    ax1.set_xlabel(r"Load $\rho$ (share of no-speculation capacity)")
    ax1.set_ylabel("Mean response time (s)")
    ex_ar = 100 * (df.static_k0 / df.dynamic - 1)
    ex_bs = 100 * (df.best_static / df.dynamic - 1)
    ex_tu = 100 * (df["tuned_at_0.3"] / df.dynamic - 1)
    ax2.plot(df.rho, ex_ar, color=GREY, marker="o", ms=3, lw=1.1)
    ax2.plot(df.rho, np.where(np.isfinite(ex_tu), ex_tu, np.nan), color=ORANGE, ls=":", marker="^", ms=3, lw=1.1)
    ax2.plot(df.rho, ex_bs, color=INK, ls="-", marker="D", ms=3, lw=1.1, mfc="none", label="Best static depth for each load")
    ax2.set_ylim(-2, 100); ax2.set_xlim(0, 1)
    ax2.set_xlabel(r"Load $\rho$")
    ax2.set_ylabel("Excess over $k^*(n)$ (%)")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="outside lower center", ncols=3, fontsize=8)
    return fig, (ax1, ax2)


def _alloc(n, w, a, d, b, v, ae, K):
    """Smallest maximizer of the weighted throughput (enumeration; absent classes get depth 0)."""
    best, bk = -1.0, (0, 0)
    for k1 in (range(K + 1) if n[0] > 0 else [0]):
        for k2 in (range(K + 1) if n[1] > 0 else [0]):
            ks = (k1, k2); m = max(ks)
            tau = a + d * m + sum(n[j] * (b[j] + v[j] * ks[j]) for j in range(2))
            r = sum(w[j] * n[j] * (1 - ae[j] ** (ks[j] + 1)) / (1 - ae[j]) for j in range(2)) / tau
            if r > best * (1 + 1e-13):
                best, bk = r, ks
    return bk


def policy_lines(n_code=5, n_max=250):
    c, cp = CFG.class_params(0.05)
    nm = ["code", "conv"]
    L = np.array([cp[x]["L"] for x in nm]); b = np.array([cp[x]["b"] for x in nm]); v = np.array([cp[x]["v"] for x in nm])
    ae = CFG.alpha_eff(np.array([cp[x]["alpha"] for x in nm]), L)
    K = CFG.K_MAX; a, d = c["a"], c["d"]
    rows = []
    for n2 in range(1, n_max + 1):
        n = (n_code, n2); M = n_code + n2
        ks = np.arange(K + 1)
        tpt = [np.min((a + d * ks + M * (b[j] + v[j] * ks)) / (M * (1 - ae[j] ** (ks + 1)) / (1 - ae[j]))) for j in range(2)]
        r = dict(n_conv=n2)
        for name, w in [("token", [1.0, 1.0]), ("completion", list(1 / L)), ("tpt", tpt)]:
            k = _alloc(n, w, a, d, b, v, ae, K); r[f"{name}_code"] = k[0]; r[f"{name}_conv"] = k[1]
        rows.append(r)
    return pd.DataFrame(rows)


def fig_policy(n_code=5):
    df = policy_lines(n_code)
    dg = pd.read_csv(os.path.join(OUT, "twoclass_azure_diag.csv")).sort_values("rho")
    c, cp = CFG.class_params(0.05)
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.4), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    for ax, name, ttl in [(axs[0], "tpt", "Token weights"), (axs[1], "completion", "Completion weights")]:
        ax.step(df.n_conv, df[f"{name}_code"], where="post", color=BLUE, lw=1.4, label="Code")
        ax.step(df.n_conv, df[f"{name}_conv"], where="post", color=ORANGE, lw=1.4, ls="--", label="Conversation")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 250]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "250"])
        ax.set_xlabel("Conversation requests")
        ax.set_title(ttl, loc="left")
        ax.set_ylim(-0.3, 6.5); ax.set_xlim(0.9, 270); ax.set_yticks(range(7))
    assert (df.tpt_code == df.token_code).all() and (df.tpt_conv == df.token_conv).all()
    axs[0].set_ylabel("Draft length")
    axs[0].legend(loc="upper right", fontsize=8)
    ax = axs[2]
    x = dg.rho.values
    lo, mid, hi = dg.opt_ratio_p05.values, dg.opt_ratio_p50.values, dg.opt_ratio_p95.values
    ax.errorbar(x, mid, yerr=[mid - lo, hi - mid], fmt="o", color=INK, ms=4, capsize=2.5, lw=1.0,
                label="Optimal (median,\n5th to 95th pct.)", zorder=3)
    ax.plot(x, dg.tpt_ratio_p50.values, color=BLUE, marker="s", ms=4, lw=1.2, mfc="none", label="Time-per-token weights")
    ax.axhline(1.0, color=GREY, ls="--", lw=1.0)
    ax.axhline(float(dg.work_ratio.iloc[0]), color="#4d4d4d", ls=":", lw=1.2)
    cr = cp["code"]["L"] / cp["conv"]["L"]
    ax.axhline(cr, color=ORANGE, ls="-.", lw=1.2)
    xr = x.max() + 0.06
    ax.text(xr, 1.0 * 1.04, "token", color="#5f5f5f", fontsize=8, ha="right", va="bottom")
    ax.text(xr, float(dg.work_ratio.iloc[0]) / 1.04, "work", color="#4d4d4d", fontsize=8, ha="right", va="top")
    ax.text(xr, cr * 1.05, "completion", color="#3a3a3a", fontsize=8, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2]); ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2"])
    ax.set_ylim(0.09, 2.6); ax.set_xlim(0.22, x.max() + 0.08)
    ax.set_xticks(x); ax.set_xticklabels([f"{v_:.1f}" for v_ in x])
    ax.set_xlabel(r"Load $\rho$")
    ax.set_ylabel("Weight per token,\nconversation / code")
    ax.set_title("Implied weights", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.35), fontsize=8, handlelength=1.5, borderaxespad=0.2)
    return fig, axs


def fig_trace():
    s = pd.read_csv(os.path.join(OUT, "trace_twoclass_summary.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.7), layout="constrained")
    styles = [("AR", "No speculation", GREY, "-", "o", "full"),
              ("best static (hindsight)", "Best static (hindsight)", "#4d4d4d", ":", "D", "none"),
              ("token", "Token weights", ORANGE, "--", "x", "full"),
              ("completion", "Completion weights", RED, "-.", "^", "none"),
              ("time per token", "Time-per-token weights", BLUE, "-", "s", "none")]
    for ax, col, ttl in [(ax1, "mean_code", "Code requests"), (ax2, "mean_conv", "Conversation requests")]:
        for pol, lab, colr, ls, mk, fill in styles:
            d = s[s.policy == pol].sort_values("rho")
            ax.plot(d.rho, d[col] / 1e3, color=colr, ls=ls, marker=mk, ms=4, lw=1.5 if pol == "time per token" else 1.1,
                    label=lab, mfc="none" if fill == "none" else colr, zorder=3 if pol == "time per token" else 2)
        ax.set_yscale("log")
        ax.set_xlabel(r"Load $\rho$")
        ax.set_title(ttl, loc="left")
        ax.set_xticks([0.3, 0.5, 0.7, 0.8, 0.9])
    ax1.set_ylabel("Mean response time (s, log scale)")
    ax1.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10]); ax1.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    ax2.set_yticks([1, 2, 5, 10, 20]); ax2.set_yticklabels(["1", "2", "5", "10", "20"])
    ax1.legend(loc="upper left", fontsize=8)
    return fig, (ax1, ax2)


def fig_stability():
    p = pd.read_csv(os.path.join(OUT, "stability_example_paths.csv"))
    s = pd.read_csv(os.path.join(OUT, "stability_context_mix.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.7), layout="constrained")
    for rule, colr, ls in [("token", ORANGE, "--"), ("AR", BLUE, "-")]:
        for i, (seed, d) in enumerate(p[p.rule == rule].groupby("seed")):
            d = d.sort_values("t_ms")
            ax1.plot(d.t_ms / 3.6e6, d.n1 + d.n2, color=colr, ls=ls, lw=1.2, marker="o" if rule == "AR" else "x", ms=2.5)
    f = pd.read_csv(os.path.join(OUT, "stability_example_facts.csv"), index_col=0).iloc[:, 0]
    tt = np.linspace(p.t_ms.max() / 40, p.t_ms.max(), 50)
    ax1.plot(tt / 3.6e6, f["growth_rate_along_ray"] * tt, color=INK, lw=0.9, ls=":")
    ax1.set_yscale("log")
    ax1.set_yticks([10, 100, 1000, 10000, 100000]); ax1.set_yticklabels(["10", "100", "1k", "10k", "100k"])
    ax1.set_ylim(2, 4e5)
    ax1.text(55, 9e4, "Token weights", color="#3a3a3a", fontsize=8, ha="center", va="bottom")
    ax1.text(62, 380, "No speculation, work or time-per-token\nweights (identical paths)", color=BLUE, fontsize=8,
             ha="center", va="bottom")
    ax1.set_xlabel("Time (hours)")
    ax1.set_ylabel("Requests in system")
    ax1.set_title("Example of Proposition 3", loc="left")
    g = s.groupby(["rho", "rule"])["mean"].mean().unstack("rule")
    for rule, lab, colr, ls, mk, fill in [("AR", "No speculation", GREY, "-", "o", "full"),
                                          ("common depth", "Common depth", "#4d4d4d", ":", "D", "none"),
                                          ("token", "Token weights", ORANGE, "--", "x", "full"),
                                          ("work", "Work weights", "#5a5a5a", (0, (5, 1, 1, 1)), "v", "none"),
                                          ("time per token", "Time-per-token weights", BLUE, "-", "s", "none")]:
        ax2.plot(g.index, g[rule] / 1e3, color=colr, ls=ls, marker=mk, ms=4, mfc="none" if fill == "none" else colr,
                 lw=1.5 if rule == "time per token" else 1.1, label=lab)
    ax2.set_yscale("log")
    ax2.set_yticks([2, 5, 10, 20, 50, 100, 200]); ax2.set_yticklabels(["2", "5", "10", "20", "50", "100", "200"])
    ax2.set_xticks([0.8, 0.9, 0.95]); ax2.set_xlim(0.78, 0.97)
    ax2.set_xlabel(r"Load $\rho$")
    ax2.set_ylabel("Mean response time (s)")
    ax2.set_title("Long and short prompts, batch cap 256", loc="left")
    ax2.set_ylim(1.5, 500)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, fontsize=8, handlelength=2.2, columnspacing=1.0)
    return fig, (ax1, ax2)
