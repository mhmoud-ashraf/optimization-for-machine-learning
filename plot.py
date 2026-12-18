"""Regenerate the convergence chart from the fixed and adaptive runs."""

import matplotlib.pyplot as plt
from matplotlib import rcParams

from descent import compare


def plot():
    trials, adaptive = compare()
    rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "steps"})
    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.subplots_adjust(left=.09, right=.94, top=.77, bottom=.16)
    fig.text(.04, .89, "How step size changes convergence", size=18,
             weight="bold", color="#17334b")
    for values, label, color, style in [
        (trials[0.1], "Fixed 0.10", "#ac4324", "--"),
        (trials[0.08], "Fixed 0.08", "#886017", "-."),
        (trials[0.07], "Fixed 0.07", "#2758ad", "-"),
        (adaptive, "Armijo", "#007265", "-"),
    ]:
        ax.semilogy(values, style, color=color, linewidth=2.2, label=label)
        ax.scatter(20, values[-1], color=color, s=32)
    ax.set_xticks(range(0, 21, 2))
    ax.set_xlabel("Gradient updates")
    ax.set_ylabel("Loss (log scale)")
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#e0e7ee")
    ax.tick_params(length=0, pad=6)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1), frameon=False)
    fig.savefig("convergence.svg", metadata={"Date": None})


if __name__ == "__main__":
    plot()
