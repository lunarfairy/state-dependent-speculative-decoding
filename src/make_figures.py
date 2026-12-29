"""Draw Figures 1-5 with plain matplotlib (no project-specific helpers). Output: ../figures/*.png"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figures as FG

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG, exist_ok=True)


def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "normal",
                         "axes.titlelocation": "left", "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
                         "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def letter(ax, s, dx=-0.18):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")


def build():
    """Return {file name: (figure, axes)} with panel letters added."""
    out = {}
    fig, axs = FG.fig_regimes(); letter(axs[0], "a", -0.16); letter(axs[1], "b", -0.2)
    out["fig1_regimes.png"] = (fig, axs)
    fig, axs = FG.fig_single(); letter(axs[0], "a"); letter(axs[1], "b")
    out["fig2_single.png"] = (fig, axs)
    fig, axs = FG.fig_policy(5); letter(axs[0], "a", -0.25); letter(axs[1], "b", -0.14); letter(axs[2], "c", -0.42)
    out["fig3_policy.png"] = (fig, axs)
    fig, axs = FG.fig_trace(); letter(axs[0], "a", -0.2); letter(axs[1], "b", -0.15)
    out["fig5_trace.png"] = (fig, axs)
    fig, axs = FG.fig_stability(); letter(axs[0], "a", -0.18); letter(axs[1], "b", -0.15)
    out["fig4_stability.png"] = (fig, axs)
    return out


if __name__ == "__main__":
    style()
    for name, (fig, _) in build().items():
        fig.savefig(os.path.join(FIG, name)); plt.close(fig)
    print("figures written to", os.path.abspath(FIG))
