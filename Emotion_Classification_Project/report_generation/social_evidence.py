"""Read the second experiment without loading any pickled models."""

import csv
import json
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RELEASE = ROOT / "everyday" / "release"
TITLE = (
    "Emotion Classification in Social Media Text Using Machine Learning: "
    "A Comparative and Reproducible Study"
)


def read_evidence():
    reference = json.loads((HERE / "social_reference.json").read_text(encoding="utf-8"))
    for path, digest in reference["sha256"].items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Follow-up evidence changed: {path}")
    checks = json.loads((RELEASE / "checksums.json").read_text(encoding="utf-8"))
    for name, digest in checks.items():
        if sha256((RELEASE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Follow-up artifact changed: {name}")
    with (RELEASE / "folds.csv").open(newline="", encoding="utf-8") as handle:
        folds = list(csv.DictReader(handle))
    return (
        reference,
        json.loads((RELEASE / "metrics.json").read_text(encoding="utf-8")),
        json.loads((RELEASE / "selection.json").read_text(encoding="utf-8")),
        folds,
    )
