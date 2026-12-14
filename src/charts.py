"""Small matplotlib charts for MLflow artifacts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, TEXT, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def equal_chance_bars(report, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=150)
    bands = list(report.index)
    vals = report["equal_chance"].to_numpy()
    labels = [f"{b}\nn={n:,}" for b, n in zip(bands, report["n_qualified"])]
    ax.bar(labels, vals, color=BLUE, width=0.6)
    for x, v in zip(labels, vals):
        ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Qualified candidates in top 10", color=MUTED, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


ORANGE = "#f47230"


def label_bias_bars(rates, path):
    """Qualified rate vs historical contact rate per age band (grouped bars)."""
    import numpy as np
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    x = np.arange(len(rates))
    w = 0.36
    for off, col, color, name in [(-w / 2 - 0.01, "truly_qualified", BLUE, "Truly qualified (ground truth)"),
                                  (w / 2 + 0.01, "contacted", ORANGE, "Contacted by recruiters (label)")]:
        ax.bar(x + off, rates[col], width=w, color=color, label=name)
        for xi, v in zip(x + off, rates[col]):
            ax.text(xi, v + 0.008, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, list(rates.index))
    ax.set_ylabel("Share of shown candidates", color=MUTED, fontsize=9)
    ax.set_title("Same qualification, far fewer contacts from age 35", color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_ylim(0, max(rates["truly_qualified"].max(), rates["contacted"].max()) * 1.3)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def proxy_bars(corr, path):
    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=150)
    corr = corr.reindex(corr.abs().sort_values().index)
    ax.barh(corr.index, corr.abs(), color=BLUE, height=0.6)
    for y, v in zip(corr.index, corr):
        ax.text(abs(v) + 0.02, y, f"{v:+.2f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("|correlation with age|", color=MUTED, fontsize=9)
    ax.set_title("Features that reveal age", color=TEXT, fontsize=10, loc="left")
    _style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


LABEL_POS = {  # per panel: label offset in points and alignment, so labels do not cover each other
    "ndcg10_recruiter_labels": {"no_proxies": (8, 3, "left"), "label_reweighted": (0, 8, "center"),
                                "habit_neutralized": (-4, -14, "left")},
    "ndcg10_true_qualification": {"no_proxies": (8, 3, "left"), "label_reweighted": (6, -13, "left"),
                                  "habit_neutralized": (-6, 8, "left")},
}


def feature_importance(names, share, title, path):
    order = sorted(range(len(names)), key=lambda i: share[i])
    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=150)
    ax.barh([names[i] for i in order], [share[i] for i in order], color=BLUE, height=0.6)
    for i in order:
        ax.text(share[i] + 0.01, names[i], f"{share[i]:.0%}", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, max(share) * 1.2)
    ax.set_xlabel("Share of total split gain", color=MUTED, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    _style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


SERIES = ["#257de0", "#f47230", "#00b894"]


def equal_chance_compare(reports, path):
    """Equal chance by age band, one bar per run (before vs after the fixes)."""
    import numpy as np
    names = list(reports)
    bands = list(next(iter(reports.values())).index)
    x = np.arange(len(bands))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7.5, 3.9), dpi=150)
    for i, (name, color) in enumerate(zip(names, SERIES)):
        vals = reports[name]["equal_chance"].reindex(bands).to_numpy()
        gap = vals.max() - vals.min()
        xs = x - 0.4 + w * (i + 0.5)
        ax.bar(xs, vals, width=w - 0.02, color=color, label=f"{name}  (gap {gap:.2f})")
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.012, f"{v:.0%}", ha="center", fontsize=7.5, color=TEXT)
    ax.set_xticks(x, bands)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Qualified candidates in top 10", color=MUTED, fontsize=9)
    ax.set_title("Equal chance by age band: before and after the fixes", color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def tradeoff(runs, path):
    """Two panels with one shared x (fairness gap): quality on recruiter labels, quality on true qualification."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150, sharex=True)
    for ax, col, title in [(axes[0], "ndcg10_recruiter_labels", "Quality on past recruiter decisions"),
                           (axes[1], "ndcg10_true_qualification", "Quality on true qualification")]:
        ax.scatter(runs["equal_chance_gap"], runs[col], s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        for _, r in runs.iterrows():
            dx, dy, ha = LABEL_POS[col].get(r["run"], (8, -3, "left"))
            ax.annotate(r["run"], (r["equal_chance_gap"], r[col]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, fontsize=8, color=TEXT)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("Equal-chance gap (lower is fairer)", color=MUTED, fontsize=9)
        ax.set_ylabel("NDCG@10", color=MUTED, fontsize=9)
        ax.set_xlim(-0.03, 0.85)
        ax.margins(y=0.15)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
