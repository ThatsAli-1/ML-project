"""Redraw the two-domain comparison directly from the held-out predictions."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .learning import N
from .predictor import RELEASE
from .verify import read_csv


def comparison(folder, destination):
    rows = read_csv(folder / "predictions.csv")
    rows = rows[rows.label < N]
    colors = ["#52677D", "#3460AB", "#007467"]
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.7))
    fig.subplots_adjust(left=0.24, right=0.90, top=0.79, bottom=0.135, hspace=0.75)
    fig.text(
        0.035,
        0.93,
        "Emotion classification on two held-out sources",
        fontsize=16,
        fontweight="bold",
        color="#16344C",
    )
    fig.text(
        0.035,
        0.872,
        "Accuracy with a required choice among six emotions. Neutral comments are excluded.",
        fontsize=10,
        color="#425D71",
    )
    for ax, (source, title) in zip(
        axes, [("GoEmotions", "Reddit comments"), ("Kaggle", "Kaggle messages")]
    ):
        group = rows[rows.source == source]
        values = [
            (group[m] == group.label).mean() for m in ["paper_svm", "mixed_words", "everyday"]
        ]
        ax.set_title(
            f"{title}  ·  n = {len(group):,}",
            loc="left",
            color="#18364F",
            size=11,
            pad=9,
            weight="bold",
        )
        bars = ax.barh([2, 1, 0], values, color=colors, height=0.58)
        ax.set_yticks([2, 1, 0], ["Paper SVM", "Mixed data, words", "Selected model"])
        ax.bar_label(
            bars, labels=[f"{v:.2%}" for v in values], padding=4, fontsize=10, color="#15324A"
        )
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="both", colors="#405A70", length=0, pad=6, labelsize=9.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DEE6EB")
        ax.spines[:].set_visible(False)
    fig.text(
        0.035,
        0.025,
        "The interactive option can abstain. Its coverage and precision are reported separately.",
        fontsize=9,
        color="#425D71",
    )
    fig.savefig(destination, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default=RELEASE, type=Path, help="Folder containing predictions.csv"
    )
    parser.add_argument("--save", default=Path("comparison.png"), type=Path)
    args = parser.parse_args()
    comparison(args.output, args.save)
