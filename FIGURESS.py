import numpy as np
import matplotlib.pyplot as plt

# ---------- Data ----------
optimizers = ["Adam", "RMSProp", "Nesterov", "Gradient descent", "Momentum", "Adagrad"]
metrics = ["ACC", "BAL ACC", "SENS", "SPEC", "ROC AUC (×100)"]

# columns: ACC, BAL ACC, SENS, SPEC, ROC AUC
table1 = np.array([
    [60.0, 61.0, 73.0, 48.9, 0.6520],
    [56.0, 57.2, 72.2, 42.2, 0.6140],
    [59.0, 58.0, 46.1, 70.0, 0.6440],
    [45.8, 48.1, 76.5, 19.6, 0.5280],
    [58.8, 59.9, 73.0, 46.7, 0.6430],
    [60.0, 58.7, 42.2, 75.2, 0.6360],
])

table2 = np.array([
    [50.4, 52.0, 72.6, 31.5, 0.5530],
    [54.8, 52.7, 26.1, 79.3, 0.5370],
    [53.0, 50.2, 15.7, 84.8, 0.5040],
    [50.6, 48.8, 26.5, 71.1, 0.4970],
    [53.0, 50.3, 17.0, 83.7, 0.5040],
    [52.4, 50.3, 23.9, 76.7, 0.5120],
])

# Put ROC AUC on the same 0-100 scale as the other metrics
for t in (table1, table2):
    t[:, 4] *= 100

# ---------- Style (crisp output) ----------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,   # embed fonts as TrueType (editable, sharp)
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)

n_opt, n_met = len(optimizers), len(metrics)
x = np.arange(n_met)
width = 0.13

for ax, data, title in zip(axes, (table1, table2), ("(a) Table I", "(b) Table II")):
    for i, (opt, c) in enumerate(zip(optimizers, colors)):
        offset = (i - (n_opt - 1) / 2) * width
        bars = ax.bar(x + offset, data[i], width, label=opt,
                      color=c, edgecolor="black", linewidth=0.6)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8,
                    f"{b.get_height():.1f}", ha="center", va="bottom",
                    fontsize=7, rotation=90)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, zorder=0)
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

axes[1].set_xticks(x)
axes[1].set_xticklabels(metrics)
axes[0].legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.22),
               frameon=False, fontsize=10)

fig.tight_layout()

# ---------- Save ----------
fig.savefig("optimizer_comparison.pdf", bbox_inches="tight")             # vector
fig.savefig("optimizer_comparison.png", dpi=600, bbox_inches="tight")    # high-res
fig.savefig("optimizer_comparison.svg", bbox_inches="tight")             # vector
plt.show()