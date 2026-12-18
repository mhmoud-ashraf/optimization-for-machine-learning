"""Compare the learning rates that keep both training objectives finite."""

import matplotlib.pyplot as plt

from regularization import data, rate_sweep


def plot():
    train, _, _ = data()
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "rates"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    fig.subplots_adjust(left=.075, right=.97, top=.70, bottom=.16, wspace=.22)
    fig.text(.045, .89, "How fast does training loss fall?", weight="bold",
             fontsize=17, color="#193552")
    fig.text(.045, .79, "Four learning rates  /  100 full-batch updates  /  Zero initialization",
             color="#405874")
    for ax, penalized, title in zip(axes, [False, True], ["Mean squared error", "Mean absolute error + cubic penalty"]):
        runs = rate_sweep(train, penalized)
        for rate, color in zip([.0001, .001, .01, .1], ["#994217", "#926003", "#116cb4", "#006b56"]):
            ax.plot(runs[rate][1], color=color, lw=2.2, label=f"{rate:g}")
        ax.set_title(title, loc="left", fontsize=11, color="#193552")
        ax.set_xlabel("Updates")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="y", color="#e1e7ef")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
               ncol=2, frameon=False, bbox_to_anchor=(.98, .99))
    fig.savefig("training.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    plot()
