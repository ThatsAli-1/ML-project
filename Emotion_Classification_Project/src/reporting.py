"""Export exact machine-readable results and compare to a separate historical record."""

import json
import os
import platform
from decimal import ROUND_HALF_UP, Decimal
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd

from .data_loader import LABELS, sha256
from .models import MODEL_FILES


def percent(x):
    return (Decimal(str(x)) * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


def compare(metrics, historical):
    """Compare full precision with printed history, rounding only for the match flag."""
    rows = []

    def add(section, model, field, old, new, decimals):
        unit = Decimal(1).scaleb(-decimals)
        match = Decimal(str(new)).quantize(unit, rounding=ROUND_HALF_UP) == Decimal(str(old))
        gap = abs(Decimal(str(new)) - Decimal(str(old)))
        if gap == 0:
            note = "Equal to printed value"
        elif match:
            note = "Within printed rounding"
        elif gap <= Decimal(5).scaleb(-decimals - 1):
            note = "Rounding boundary. Historical unrounded value unavailable."
        else:
            note = "Unresolved. Historical row IDs, folds and fitted models unavailable."
        rows.append(
            dict(
                section=section,
                model=model,
                field=field,
                milestone=old,
                reproduced=new,
                absolute_difference=str(gap),
                decimals=decimals,
                match=match,
                explanation=note,
            )
        )

    for name, model in metrics["models"].items():
        before = historical["models"][name]
        for key in (
            "cv_mean",
            "cv_std",
            "accuracy_pct",
            "macro_precision",
            "macro_recall",
            "macro_f1",
        ):
            pct = key == "accuracy_pct"
            add(
                "model",
                name,
                key,
                before[key],
                float(100 * Decimal(str(model["accuracy"]))) if pct else model[key],
                2 if pct else 4,
            )
        if "per_class" not in before:
            continue
        for i, label in enumerate(LABELS):
            for key, old in before["per_class"][label].items():
                add(
                    "class",
                    name,
                    f"{label}.{key}",
                    old,
                    model["per_class"][label][key],
                    0 if key == "support" else 4,
                )
            for j, predicted in enumerate(LABELS):
                add(
                    "matrix",
                    name,
                    f"{label}->{predicted}",
                    before["confusion_matrix"][i][j],
                    model["confusion_matrix"][i][j],
                    0,
                )

    for key, value in metrics["audit"].items():
        add("audit", "", key, historical["audit"][key], value, 0)
    for part, counts in metrics["distribution"].items():
        for i, label in enumerate(LABELS):
            add(
                "distribution",
                "",
                f"{part}.{label}",
                historical["distribution"][part][i],
                counts[i],
                0,
            )
    return rows


def save_models(root, pipelines):
    """Persist fitted preprocessing and classifier parameters as one object per candidate."""
    for name, pipeline in pipelines.items():
        joblib.dump(pipeline, root / "saved_models" / MODEL_FILES[name], compress=3)


def save_tables(root, metrics, predictions, timings, membership, profile):
    folder = root / "results"

    def csv(name, data):
        pd.DataFrame(data).to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")

    write_json(folder / "metrics.json", metrics)
    write_json(folder / "data_profile.json", profile)
    csv("predictions", predictions)
    csv("timings", timings)
    csv("split_manifest", membership)
    csv(
        "dataset_audit", [{"stage": key, "count": value} for key, value in metrics["audit"].items()]
    )
    csv("distribution", {"emotion": LABELS, **metrics["distribution"]})
    models = metrics["models"]
    fields = (
        "cv_mean",
        "cv_std",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    )
    csv(
        "model_comparison",
        [{"model": name, **{key: model[key] for key in fields}} for name, model in models.items()],
    )
    csv(
        "class_metrics",
        [
            {"model": name, "emotion": label, **values}
            for name, model in models.items()
            for label, values in model["per_class"].items()
        ],
    )
    csv(
        "cross_validation",
        [
            {"model": name, "fold": i, "macro_f1": score}
            for name, model in models.items()
            for i, score in enumerate(model["cv_scores"], 1)
        ],
    )
    before = json.loads((root / "report_generation/milestone.json").read_text(encoding="utf-8"))
    comparison = compare(metrics, before)
    csv("milestone_comparison", comparison)
    return comparison


def environment(root):
    """Capture software and hardware without logging personal paths or hostnames."""
    packages = [
        line.split("==")[0]
        for line in (root / "requirements.txt").read_text().splitlines()
        if "==" in line
    ]
    versions = {"python": platform.python_version(), **{pkg: version(pkg) for pkg in packages}}
    hardware = {
        "os": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "logical_cpus_visible": os.cpu_count(),
        "processor": platform.processor(),
    }
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text().splitlines():
            if line.startswith("model name"):
                hardware["processor"] = line.split(":", 1)[1].strip()
                break
    for limit in ("cpu.max", "memory.max"):
        path = Path("/sys/fs/cgroup") / limit
        if path.is_file():
            hardware[limit] = path.read_text().strip()
    return versions, hardware


def finish_run(root, config, fingerprint, metrics, comparison, started):
    folder = root / "results"
    split_hash = sha256(folder / "split_manifest.csv")
    versions, hardware = environment(root)
    write_json(
        folder / "run_metadata.json",
        dict(
            experiment=config["experiment"],
            started_utc=started,
            dataset_sha256=fingerprint,
            split_sha256=split_hash,
            versions=versions,
            hardware=hardware,
            config=config,
            source=config["source"],
            blas_threads=1,
            cv_sd_ddof=0,
            sampling="Stratified train_test_split with train_size for both draws. Use first return.",
        ),
    )
    winner = metrics["selected_model"]
    lines = [
        "# Reproduction record",
        "",
        f"Run started {started}.",
        f"Dataset SHA-256 `{fingerprint}`",
        "",
        f"Split SHA-256 `{split_hash}`",
        "",
        "The ordered manifest encodes the test partition as fold 0.",
        "No normalized text occurs on both sides of the split.",
        f"Training CV selected **{winner}** before the held-out scores were computed.",
        "",
        "| Candidate | CV mean | Fold SD | Test accuracy | Test macro-F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in metrics["models"].items():
        lines.append(
            f"| {name} | {row['cv_mean']:.4f} | {row['cv_std']:.4f} | "
            f"{percent(row['accuracy'])}% | {row['macro_f1']:.4f} |"
        )
    lines += ["", "## Historical comparison", ""]
    for section in ("audit", "distribution", "model", "class", "matrix"):
        selected = [r for r in comparison if r["section"] == section]
        lines.append(
            f"- {section} matches at published precision "
            f"{sum(r['match'] for r in selected)}/{len(selected)}"
        )
    lines += [
        "",
        "See milestone_comparison.csv for every difference. The previous split IDs, "
        "fold assignments and implementation were unavailable. Matching class totals "
        "cannot establish that the same records were sampled.",
        "",
        "See run_metadata.json for the fixed settings and software versions. "
        "The selected pipeline accepts raw English messages via predict.py.",
        "",
        "Run `python verify_results.py` against the frozen submission to check this run.",
    ]
    (folder / "reproducibility.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
