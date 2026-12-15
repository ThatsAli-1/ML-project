"""Draw each figure directly from the current run and the separate milestone record."""

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

INK, TEAL, GOLD = "#18364C", "#00736B", "#AB5318"
MUTED, GRID, PALE = "#476075", "#D4E0E5", "#EEF4F6"
PALETTE = [INK, GOLD, TEAL]
HEAT = LinearSegmentedColormap.from_list("row_share", ["#F0F5F6", "#87C6BB", "#005853"])
STYLE = {
    "font.size": 10.6,
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "xtick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.bottom": False,
    "axes.spines.left": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
}


def _canvas(height, title):
    fig = Figure(figsize=(7.44, height))
    fig.text(0.015, 1 - 0.09 / height, title, va="top", size=13.3, weight="bold")
    return fig


def _save(fig, folder, stem):
    fig.savefig(folder / f"{stem}.png", dpi=300)
    # Suppress wall-clock metadata so identical PDFs can be compared by hash.
    fig.savefig(folder / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.clear()


def _rows(fig, rect, names):
    """Use a common row order and leave space on the right for exact values."""
    ax = fig.add_axes(rect)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis="y", pad=8)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    return ax


def _column(ax, x, header, strings, color=INK, bold=False, marker=None):
    """Place a column in figure coordinates while aligning values with data rows."""
    fig = ax.get_figure()
    top = ax.get_position().y1
    header_y = top + 0.13 / fig.get_figheight()
    fig.text(x, header_y, header, ha="center", va="center", color=color, size=9.8, weight="bold")
    if marker:
        fig.add_artist(
            mpl.lines.Line2D(
                [x],
                [header_y + 0.17 / fig.get_figheight()],
                transform=fig.transFigure,
                marker=marker,
                ms=5,
                color=color,
            )
        )
    for i, value in enumerate(strings):
        ax.text(
            x,
            i,
            value,
            va="center",
            ha="center",
            color=color,
            weight="bold" if bold else "normal",
            transform=mpl.transforms.blended_transform_factory(fig.transFigure, ax.transData),
        )


def _counts(folder, labels, counts):
    for key, stem, heading, color in [
        ("original", "class_original", "Original", INK),
        ("retained", "class_cleaned", "Retained", TEAL),
    ]:
        n = counts[key]
        fig = _canvas(3.4, f"{heading} class distribution  ·  {sum(n):,} records")
        ax = _rows(fig, [0.15, 0.105, 0.56, 0.7], labels)
        ax.barh(range(len(n)), n, height=0.52, color=color)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        _column(ax, 0.805, "Records", [f"{v:,}" for v in n], color, bold=True)
        _column(ax, 0.932, "Share", [f"{v / sum(n):.1%}" for v in n])
        _save(fig, folder, stem)

    for left, right, stem, title in [
        ("original", "retained", "class_retention", "Class counts before and after cleaning"),
        ("train", "test", "split_distribution", "Stratified training and test samples"),
    ]:
        fig = _canvas(4.02, title)
        retention = left == "original"
        ax = _rows(fig, [0.15, 0.09, 0.46 if retention else 0.56, 0.735], labels)
        for j, key in enumerate((left, right)):
            series = counts[key]
            color = INK if j == 0 else TEAL
            ax.barh(np.arange(len(series)) + (j - 0.5) * 0.33, series, height=0.28, color=color)
            x = (0.693 if retention else 0.805) + 0.125 * j
            _column(ax, x, key.capitalize(), [f"{v:,}" for v in series], color, marker="s")
        if retention:
            shares = [f"{b / a:.1%}" for a, b in zip(counts[left], counts[right])]
            _column(ax, 0.935, "Kept", shares, MUTED)
        ax.text(0, 1.04, "Records", transform=ax.transAxes, color=MUTED, size=9.7)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        _save(fig, folder, stem)


def _audit(folder, audit):
    total = audit["original_records"]
    fig = _canvas(3.6, f"Preprocessing outcomes  ·  {total:,} input records")
    names = [
        "Invalid labels",
        "Empty cleaned texts",
        "Records in conflicting groups",
        "Further duplicate copies",
        "Unique records retained",
    ]
    values = [
        audit[k]
        for k in (
            "invalid_labels",
            "empty_texts",
            "conflicting_records",
            "duplicate_records",
            "retained_records",
        )
    ]
    colors = [MUTED, MUTED, GOLD, INK, TEAL]
    ax = _rows(fig, [0.336, 0.185, 0.35, 0.62], names)
    ax.barh(range(len(names)), np.array(values) / total, height=0.51, color=colors)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 5))
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    _column(ax, 0.785, "Records", [f"{v:,}" for v in values], bold=True)
    _column(ax, 0.924, "Share", [f"{v / total:.2%}" for v in values])
    fig.text(
        0.015,
        0.032,
        f"Conflicting groups contain {audit['conflicting_groups']:,} "
        "distinct cleaned texts with more than one label.",
        size=9.7,
        color=MUTED,
    )
    _save(fig, folder, "preprocessing")


def _scores(folder, models):
    for key, title in [("accuracy", "Held-out accuracy"), ("macro_f1", "Held-out macro-F1")]:
        fig = _canvas(2.96, title)
        ax = _rows(fig, [0.235, 0.13, 0.61, 0.645], list(models))
        scores = [m[key] for m in models.values()]
        ax.barh(range(len(models)), scores, height=0.49, color=TEAL)
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))
        if key == "accuracy":
            ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
            percentages = [Decimal(str(v)) * 100 for v in scores]
            values = [
                f"{p.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%" for p in percentages
            ]
        else:
            values = [f"{v:.4f}" for v in scores]
        _column(ax, 0.922, "Score", values, TEAL, bold=True)
        _save(fig, folder, key)


def _profile(folder, rows, title, by_class=False):
    """Plot positions on the score axis and give exact values in matching columns."""
    fig = _canvas(3.72 if by_class else 3.3, title)
    left = 0.155 if by_class else 0.235
    ax = _rows(fig, [left, 0.106, 0.586 - left, 0.665], list(rows))
    values = []
    for j, label in enumerate(["Precision", "Recall", "F1"]):
        key = ("" if by_class else "macro_") + label.lower()
        scores = [r[key] for r in rows.values()]
        marker, color = ["o", "^", "s"][j], PALETTE[j]
        ax.scatter(
            scores,
            np.arange(len(rows)) + (j - 1) * 0.24,
            marker=marker,
            color=color,
            s=28,
            clip_on=False,
        )
        values.extend(scores)
        _column(
            ax,
            0.678 + j * 0.12,
            label,
            [f"{s:.4f}" for s in scores],
            color=color,
            bold=(j == 2),
            marker=marker,
        )
    # A labelled, local dot-plot scale reveals small per-class differences.
    lower = np.floor(min(values) * 10) / 10 if by_class else 0
    ax.set_xlim(min(lower, 0.9), 1)
    ax.set_xticks(np.linspace(min(lower, 0.9), 1, 6))
    _save(fig, folder, "per_class" if by_class else "macro_scores")


def _cv(folder, models):
    folds = len(next(iter(models.values()))["cv_scores"])
    fig = _canvas(3.12, f"Training macro-F1 across {folds} validation folds")
    means = np.array([m["cv_mean"] for m in models.values()])
    sds = np.array([m["cv_std"] for m in models.values()])
    # Full scale preserves the baseline. A second view shows small fold SDs.
    trained = np.array([name != "Majority baseline" for name in models])
    low = np.floor((means - sds)[trained].min() * 100) / 100
    high = np.ceil((means + sds)[trained].max() * 100) / 100
    for i, (start, lo, hi, caption) in enumerate(
        [
            (0.237, 0, 1, "Full range"),
            (0.51, low, high, "Detail"),
        ]
    ):
        ax = _rows(fig, [start, 0.117, 0.205, 0.66], list(models) if i == 0 else [""] * len(models))
        ax.set_xlim(lo, hi)
        ax.set_xticks(np.linspace(lo, hi, 3))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}" if i else "{x:.1f}"))
        mask = trained if i else np.ones(len(models), dtype=bool)
        ax.errorbar(
            means[mask],
            np.where(mask)[0],
            xerr=sds[mask],
            fmt="o",
            color=TEAL,
            ms=5,
            capsize=4,
            lw=1.55,
        )
        fig.text(start + 0.1025, 0.817, caption, weight="bold", ha="center", size=9.8)
    _column(ax, 0.863, "Mean ± SD", [f"{m:.4f} ± {s:.4f}" for m, s in zip(means, sds)])
    _save(fig, folder, "cv_performance")


def _historical(folder, models, old):
    fig = _canvas(3.42, "Held-out macro-F1 compared with the milestone")
    ax = _rows(fig, [0.235, 0.114, 0.35, 0.663], list(models))
    current = [m["macro_f1"] for m in models.values()]
    previous = [old[k]["macro_f1"] for k in models]
    for j, (header, scores) in enumerate([("Milestone", previous), ("This run", current)]):
        color = INK if j == 0 else TEAL
        ax.barh(np.arange(len(models)) + (j - 0.5) * 0.33, scores, height=0.28, color=color)
        _column(ax, 0.673 + 0.126 * j, header, [f"{s:.4f}" for s in scores], color, marker="s")
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6))
    _column(ax, 0.929, "Abs. gap", [f"{abs(x - y):.4f}" for x, y in zip(current, previous)])
    _save(fig, folder, "milestone_comparison")


def _matrix(fig, rect, title, labels, matrix, compact):
    ax = fig.add_axes(rect)
    counts = np.asarray(matrix)
    totals = counts.sum(axis=1, keepdims=True)
    shares = counts / np.maximum(totals, 1)
    ax.pcolormesh(shares, cmap=HEAT, vmin=0, vmax=1, edgecolors="white", linewidth=1)
    for (row, col), count in np.ndenumerate(counts):
        ax.text(
            col + 0.5,
            row + 0.5,
            str(count),
            va="center",
            ha="center",
            size=9.4 if compact else 12,
            color="white" if shares[row, col] >= 0.7 else INK,
        )
    ticks = np.arange(len(labels)) + 0.5
    ax.set_yticks(ticks, labels, size=9.6 if compact else 11)
    ax.set_xticks(
        ticks, [s[:3] for s in labels] if compact else labels, size=9.5 if compact else 10.8
    )
    ax.invert_yaxis()
    if compact:
        ax.set_title(title, weight="bold", color=INK, fontsize=11.5, pad=6)


def _matrix_legend(fig):
    fig.text(
        0.015,
        0.926,
        "Rows show actual labels and columns show predictions. Cells give test counts.",
        size=10,
        color=MUTED,
    )
    fig.text(0.015, 0.035, "Share of each row", size=10, color=MUTED)
    bar = fig.add_axes([0.283, 0.04, 0.68, 0.021])
    bar.pcolormesh(np.linspace(0, 1, 256)[None, :], cmap=HEAT)
    bar.set_yticks([])
    bar.set_xticks(np.linspace(0, 256, 5), ["0%", "25%", "50%", "75%", "100%"])


def _confusion(folder, models, labels):
    grid = _canvas(6.36, "Held-out confusion matrices")
    _matrix_legend(grid)
    for i, (name, model) in enumerate(models.items()):
        matrix = model["confusion_matrix"]
        rect = [0.106 + 0.508 * (i % 2), 0.555 - 0.424 * (i // 2), 0.367, 0.305]
        _matrix(grid, rect, name, labels, matrix, True)
        fig = _canvas(5.55, f"Confusion matrix  ·  {name}")
        _matrix_legend(fig)
        _matrix(fig, [0.145, 0.164, 0.823, 0.709], name, labels, matrix, False)
        _save(fig, folder, "confusion_" + name.lower().replace(" ", "_"))
    _save(grid, folder, "confusion_all")


def _workflow(folder, report):
    """Trace selection on training data and the separate path of held-out texts."""
    audit = report["audit"]
    train, test = [sum(report["distribution"][key]) for key in ("train", "test")]
    folds = len(next(iter(report["models"].values()))["cv_scores"])
    fig = Figure(figsize=(7.44, 3.3))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    centers = [0.15, 0.475, 0.8]
    rows = [0.842, 0.5, 0.158]
    nodes = [
        [
            ("Kaggle source", f"{audit['original_records']:,} texts"),
            ("Clean and filter", f"{audit['retained_records']:,} unique texts"),
            ("Stratified sample", f"{train + test:,} texts"),
        ],
        [
            ("Model selection", "Highest mean macro-F1"),
            (f"{folds}-fold validation", "Refit TF-IDF and model"),
            ("Training set", f"{train:,} texts"),
        ],
        [
            ("Refit all pipelines", "Full training set"),
            ("Evaluate once", "Compare test predictions"),
            ("Held-out test set", f"{test:,} texts"),
        ],
    ]
    for r, row in enumerate(nodes):
        for c, (title, body) in enumerate(row):
            x, y = centers[c], rows[r]
            fill = [PALE, "#E1F2EE", "#F9EFE5"][r]
            color = [INK, TEAL, GOLD][r]
            ax.add_patch(Rectangle((x - 0.139, y - 0.122), 0.278, 0.244, fc=fill))
            ax.text(
                x, y + 0.041, title, size=10.8, weight="bold", ha="center", va="center", color=color
            )
            ax.text(x, y - 0.045, body, ha="center", va="center", size=9.5)

    def arrow(start, end):
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="-|>", lw=1.3, color=MUTED, shrinkA=1.5, shrinkB=1.5),
        )

    for r, steps in enumerate([[(0, 1), (1, 2)], [(2, 1), (1, 0)], [(0, 1), (2, 1)]]):
        for a, b in steps:
            dx = 0.139 * (b - a)
            arrow((centers[a] + dx, rows[r]), (centers[b] - dx, rows[r]))
    arrow((centers[0], rows[1] - 0.122), (centers[0], rows[2] + 0.122))
    ax.plot([0.939, 0.978, 0.978], [rows[0], rows[0], rows[2]], color=MUTED, lw=1.3)
    for y in rows[1:]:
        arrow((0.98, y), (0.939, y))
    _save(fig, folder, "workflow")


def generate_figures(root):
    """Write the complete PNG and vector PDF set without fitting any estimators."""
    root = Path(root)
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    report = json.loads((root / "results/metrics.json").read_text(encoding="utf-8"))
    old = json.loads((root / "report_generation/milestone.json").read_text(encoding="utf-8"))
    labels = [s.capitalize() for s in report["labels"]]
    models = report["models"]
    selected = report["selected_model"]
    classes = {s.capitalize(): models[selected]["per_class"][s] for s in report["labels"]}
    with mpl.rc_context(STYLE):
        _counts(folder, labels, report["distribution"])
        _audit(folder, report["audit"])
        _scores(folder, models)
        _profile(folder, models, "Held-out macro averages")
        _profile(folder, classes, f"Held-out performance by emotion  ·  {selected}", True)
        _cv(folder, models)
        _historical(folder, models, old["models"])
        _confusion(folder, models, labels)
        _workflow(folder, report)
