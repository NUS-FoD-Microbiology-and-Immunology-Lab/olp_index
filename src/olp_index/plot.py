from pathlib import Path

import matplotlib
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def cut_label(cut: str) -> str:
    return f"top {cut[3:]} by MDA" if cut.startswith("top") else f"MDA > {float(cut):g}"


def plot_roc(curves: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for (set_name, g), color in zip(curves.groupby("set", sort=False), ["#1f77b4", "#d62728"]):
        ax.plot(g.fpr, g.tpr, color=color, lw=2, label=f"{set_name} (AUROC {g.auroc.iloc[0]:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    ax.set(xlabel="1 - specificity", ylabel="sensitivity", title=title, xlim=(0, 1), ylim=(0, 1.01))
    ax.title.set_fontsize(9)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)