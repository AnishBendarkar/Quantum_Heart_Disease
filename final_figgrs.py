"""Clear IEEE one-column figures (3.5 in wide) with large, readable value labels.

Run:   pip install matplotlib numpy
       python ieee_figures.py
Makes in the folder "figures" (each as .pdf, .svg and 600 dpi .png):
  fig_6qubits, fig_12qubits   balanced accuracy, sensitivity and specificity
  fig_qubit_comparison        balanced accuracy for 6 and 12 qubits
Insert the files at 100% size (do not stretch them).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "figures"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path", "savefig.dpi": 600,
})
BLUE, ORANGE, GREEN, PINK = "#0072B2", "#E69F00", "#009E73", "#CC79A7"
LABEL = 8                                  # size of the numbers printed on the bars (pt)

NAMES = ["Adam", "RMSProp", "Nesterov", "Grad. descent", "Momentum", "Adagrad"]
D6 = {"Balanced accuracy": [61.0, 57.2, 58.0, 48.1, 59.9, 58.7],
      "Sensitivity": [73.0, 72.2, 46.1, 76.5, 73.0, 42.2],
      "Specificity": [48.9, 42.2, 70.0, 19.6, 46.7, 75.2]}
D12 = {"Balanced accuracy": [52.0, 52.7, 50.2, 48.8, 50.3, 50.3],
       "Sensitivity": [72.6, 26.1, 15.7, 26.5, 17.0, 23.9],
       "Specificity": [31.5, 79.3, 84.8, 71.1, 83.7, 76.7]}


def label(ax, bars, fmt, box=False):
    """Numbers on the bars, with a white background so lines never cross them."""
    for t in ax.bar_label(bars, fmt=fmt, fontsize=LABEL, padding=2):
        if box:
            t.set_bbox(dict(fc="white", ec="none", pad=0.2))


def finish(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.invert_yaxis()                      # first optimizer at the top


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)
    print("saved", name)


def results_figure(data, name):
    fig, a = plt.subplots(figsize=(3.5, 3.7), layout="constrained")
    y = np.arange(6); h = 0.26
    for i, (lab, c) in enumerate([("Balanced accuracy", BLUE), ("Sensitivity", ORANGE), ("Specificity", GREEN)]):
        bars = a.barh(y + (i - 1) * h, data[lab], h, color=c, label=lab)
        label(a, bars, "%.1f")
    a.set_yticks(y); a.set_yticklabels(NAMES)
    a.set_xlim(0, 112); a.set_xticks(range(0, 101, 20)); a.set_xlabel("Score (%)")
    a.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), columnspacing=0.8,
             handlelength=0.9, handletextpad=0.4, fontsize=8)
    finish(a)
    save(fig, name)


def comparison_figure(name):
    fig, ax = plt.subplots(figsize=(3.5, 3.4), layout="constrained")
    y = np.arange(6); h = 0.38
    b1 = ax.barh(y - h / 2, D6["Balanced accuracy"], h, color=BLUE, label="6 qubits")
    b2 = ax.barh(y + h / 2, D12["Balanced accuracy"], h, color=ORANGE, label="12 qubits")
    for bars in (b1, b2):
        label(ax, bars, "%.1f", box=True)
    ax.axvline(50, color="#666666", lw=0.9, ls="--", zorder=0)
    ax.set_yticks(y); ax.set_yticklabels(NAMES)
    ax.set_xlim(40, 66); ax.set_xlabel("Balanced accuracy (%)")
    ax.legend(ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.0, columnspacing=1.2)
    finish(ax)
    save(fig, name)


if __name__ == "__main__":
    results_figure(D6, "fig_6qubits")
    results_figure(D12, "fig_12qubits")
    comparison_figure("fig_qubit_comparison")
