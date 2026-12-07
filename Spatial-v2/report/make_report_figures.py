"""Report figures, made only from the non-confidential aggregates (run from the report folder).

    python make_report_figures.py            # reads ../non-confidential/aggregates.csv
"""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join("..", "non-confidential")
OUT = "figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.3, "lines.markersize": 3.5,
    "font.family": "serif", "pdf.fonttype": 42,
})
COLORS = {"PDP": "#3d6fb6", "MC dropout": "#d1495b", "Deep ensemble": "#2e933c"}
ORDER = ["PDP", "MC dropout", "Deep ensemble"]

agg = pd.read_csv(os.path.join(SRC, "aggregates.csv"))
main = agg[(agg.run == "main split")]


def fraction_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100])
    ax.set_xticklabels(["10%", "25%", "50%", "100%"])
    ax.minorticks_off()
    ax.set_xlabel("training blocks")


def line(ax, d, col, method, ls="-", label=None, err=True):
    d = d.sort_values("fraction")
    yerr = d[col + "_sd"].fillna(0) if err and col + "_sd" in d else None
    ax.errorbar(d.fraction * 100, d[col], yerr=yerr, color=COLORS[method], ls=ls, marker="o",
                capsize=2, elinewidth=0.8, label=label)


# ---------- Figure 1: data efficiency (main split, mean +- SD over the draws of training blocks)
fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.0))
allrows = main[main.group == "all"]
for m in ORDER:
    raw = allrows[(allrows.method == m) & (allrows.variant == "raw")]
    line(ax[0], raw, "crps", m, label=m)
    line(ax[1], raw, "cover95", m, label=f"{m}, raw")
    rec = allrows[(allrows.method == m) & (allrows.variant == "recalibrated")]
    if len(rec):
        line(ax[1], rec, "cover95", m, ls="--", label=f"{m}, recalibrated", err=False)
    if m != "PDP":
        line(ax[2], raw, "mean_epis_sd_log", m, label=m)
    line(ax[3], raw, "mean_alea_sd_log", m, label=m)
ax[1].axhline(0.95, color="k", lw=0.7, ls=":")
titles = ["(a) CRPS (µg m$^{-3}$)", "(b) 95% interval coverage", "(c) epistemic SD (log scale)", "(d) aleatoric SD (log scale)"]
for a, t in zip(ax, titles):
    fraction_axis(a)
    a.set_title(t)
handles = [plt.Line2D([], [], color=COLORS[m], marker="o", label=m) for m in ORDER]
handles += [plt.Line2D([], [], color="k", ls="-", label="raw"), plt.Line2D([], [], color="k", ls="--", label="recalibrated (b)")]
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0))
ax[2].set_ylim(bottom=0)
plt.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.88))
plt.savefig(os.path.join(OUT, "fig_data_efficiency.pdf"))
plt.close()

# ---------- Figure 2: stations vs cars (main split, raw): bias and coverage
fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.9))
for m in ORDER:
    for group, ls in [("car", "-"), ("station", "--")]:
        d = main[(main.method == m) & (main.variant == "raw") & (main.group == group)]
        line(ax[0], d, "bias_mean", m, ls=ls, label=f"{m}, {group}s" if m == ORDER[0] or True else None, err=False)
        line(ax[1], d, "cover95", m, ls=ls, err=False)
        if m != "PDP":
            line(ax[2], d, "mean_epis_sd_log", m, ls=ls, err=False)
ax[0].axhline(0, color="k", lw=0.7, ls=":")
ax[1].axhline(0.95, color="k", lw=0.7, ls=":")
for a, t in zip(ax, ["(a) bias of the mean (µg m$^{-3}$)", "(b) 95% interval coverage", "(c) epistemic SD (log scale)"]):
    fraction_axis(a)
    a.set_title(t)
handles = [plt.Line2D([], [], color=COLORS[m], marker="o", label=m) for m in ORDER]
handles += [plt.Line2D([], [], color="k", ls="-", label="cars"), plt.Line2D([], [], color="k", ls="--", label="stations")]
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0))
ax[2].set_ylim(bottom=0)
plt.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.87))
plt.savefig(os.path.join(OUT, "fig_stations.pdf"))
plt.close()

print("wrote", OUT + "/fig_data_efficiency.pdf,", OUT + "/fig_stations.pdf")
