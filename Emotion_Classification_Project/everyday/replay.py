"""Reconstruct every holdout and check the interactive model on its raw inputs."""

import argparse
import csv
import hashlib
from pathlib import Path

import pandas as pd

from predict import load_selected, predict_emotion
from src.data_loader import LABELS

from .corpus import PROJECT, assert_disjoint, development, go_rows
from .encoder import BASE
from .experiment import check_paper_inputs
from .predictor import RELEASE, Predictor
from .verify import check, read_csv, verify


def replay(data, cache, release):
    """Ignore feature caches. Exercise the actual message-at-a-time path."""
    verify(release)
    check_paper_inputs()
    fit, dev, kaggle_test, reserved = development(data, cache / "godata")
    comments = go_rows(cache / "godata", "test", reserved | set(fit.key) | set(dev.key))
    assert_disjoint(fit, dev, kaggle_test, comments)
    raw = (
        pd.read_csv(
            cache / "godata/test.tsv",
            sep="\t",
            quoting=csv.QUOTE_NONE,
            keep_default_na=False,
            names=["message", "labels", "id"],
            dtype=str,
        )
        .set_index("id")
        .message
    )
    model = Predictor(release, cache / "encoder")
    baseline = load_selected()
    records = read_csv(release / "predictions.csv").set_index("key_sha256")
    check(len(records) == len(kaggle_test) + len(comments), "Test size mismatch")
    for group in (kaggle_test, comments):
        for row in group.itertuples():
            message = raw.at[row.id] if row.source == "GoEmotions" else row.text
            key = hashlib.sha256(row.key.encode()).hexdigest()
            saved = records.loc[key]
            check(
                saved.source == row.source and saved.label == row.label, f"Input mismatch: {key}"
            )
            check(
                predict_emotion(baseline, message) == LABELS[saved.paper_svm],
                f"Baseline mismatch: {key}",
            )
            winner, lead = model.rank(message)
            check(
                winner == saved.everyday and (lead > model.bundle["threshold"]) == saved.answered,
                f"Comment prediction mismatch: {key}",
            )
        print(f"Replayed {len(group)} {group.source.iloc[0]} examples.", flush=True)
    print("PASS | All held-out labels, model predictions and abstention decisions matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT / "data/text.csv")
    parser.add_argument("--cache", type=Path, default=BASE / ".cache")
    parser.add_argument("--output", type=Path, default=RELEASE)
    args = parser.parse_args()
    if not args.dataset.is_file():
        parser.error("Provide the Kaggle v1 data/text.csv. See data/README.md.")
    replay(args.dataset, args.cache, args.output)
