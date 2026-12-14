"""Check the new evidence from disk without network access or raw comments."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from .corpus import PROJECT, TARGETS
from .encoder import digest
from .learning import RECIPES, N
from .predictor import RELEASE


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def verify(path=RELEASE):
    def read(name):
        return json.loads((path / name).read_text(encoding="utf-8"))

    checksums = read("checksums.json")
    check(
        set(checksums)
        == {
            "selection.json",
            "folds.csv",
            "thresholds.csv",
            "metrics.json",
            "classifier.joblib",
            "predictions.csv",
        },
        "Missing checksum entries",
    )
    for name, sha in checksums.items():
        check(digest(path / name) == sha, f"Checksum mismatch in {name}")
    lock = read("selection.json")
    check(lock["model_sha256"] == checksums["classifier.joblib"], "Wrong model")
    check(lock["labels"] == TARGETS, "Label order changed")
    folds = read_csv(path / "folds.csv")
    for choice in RECIPES:
        part = folds[folds.recipe == choice.name]
        check(sorted(part.fold) == [1, 2, 3], f"Incomplete folds for {choice.name}")
    check(len(folds) == 3 * len(RECIPES), "Unexpected candidates")
    score = (folds.Kaggle + folds.GoEmotions) / 2
    check(np.allclose(score, folds.objective), "Incorrect CV objective")
    check(
        score.groupby(folds.recipe, sort=False).mean().idxmax() == lock["recipe"],
        "Wrong CV choice",
    )
    sweep = read_csv(path / "thresholds.csv")
    check(np.array_equal(sweep.threshold.to_numpy(), np.arange(21) / 20), "Wrong threshold grid")
    pool = sweep[sweep.answered_emotions >= 0.5 * sweep.emotion_count]
    quality = (
        2
        * pool.correct_emotions
        / (pool.emotion_count + pool.answered_emotions + pool.answered_neutral)
    )
    check(float(pool.loc[quality.idxmax(), "threshold"]) == lock["threshold"], "Invalid threshold")
    tests = read_csv(path / "predictions.csv")
    check(
        tests.key_sha256.is_unique and tests.key_sha256.str.fullmatch("[0-9a-f]{64}").all(),
        "Invalid or repeated held-out texts",
    )
    previous = set(pd.read_csv(PROJECT / "results/split_manifest.csv").text_sha256)
    check(previous.isdisjoint(tests.key_sha256), "Primary paper rows reused in this holdout")
    check(
        set(tests.source) == {"GoEmotions", "Kaggle"} and (tests.source == "Kaggle").sum() == 4000,
        "Incorrect test partitions",
    )
    check(tests.label.isin(range(N + 1)).all(), "Invalid reference label")
    check(
        np.isfinite(tests.lead).all()
        and (tests.answered == (tests.lead > lock["threshold"])).all(),
        "Gate decisions differ from the selected rule",
    )
    metrics = read("metrics.json")
    for source, frame in tests.groupby("source"):
        emotion = frame[frame.label < N]
        for col in ["paper_svm", "mixed_words", "everyday"]:
            check(frame[col].isin(range(N)).all(), f"Invalid class for {col}")
            actual = metrics[source][col]
            correct = (emotion.label == emotion[col]).sum()
            f1 = f1_score(
                emotion.label, emotion[col], average="macro", labels=range(N), zero_division=0
            )
            matrix = confusion_matrix(emotion.label, emotion[col], labels=range(N)).tolist()
            check(
                correct / len(emotion) == actual["accuracy"]
                and f1 == actual["macro_f1"]
                and matrix == actual["confusion_matrix"],
                f"Mismatch for {source}/{col}",
            )
        for name, sub in [
            ("feel", emotion[emotion.has_feel]),
            ("no_feel", emotion[~emotion.has_feel]),
            ("short", emotion[emotion.words <= 3]),
        ]:
            if len(sub):
                actual = metrics[source]["slices"][name]
                check(
                    actual["n"] == len(sub)
                    and all(
                        actual[m] == (sub.label == sub[m]).sum() for m in ("paper_svm", "everyday")
                    ),
                    f"Mismatch for {source}/{name}",
                )
        answered = frame[frame.answered]
        right = int((answered.label == answered.everyday).sum())
        neutral = frame[frame.label == N]
        gate = metrics[source]["selective"]
        check(
            gate["correct_emotions"] == right
            and gate["emotion_count"] == len(emotion)
            and gate["answered_emotions"] == emotion.answered.sum()
            and gate["answered_neutral"] == neutral.answered.sum()
            and gate["neutral_count"] == len(neutral)
            and gate["precision"] == right / max(len(answered), 1)
            and gate["recall"] == right / len(emotion)
            and gate["emotion_coverage"] == emotion.answered.sum() / len(emotion)
            and gate["micro_f1"] == 2 * right / (len(emotion) + len(answered)),
            f"Invalid gate for {source}",
        )
        if len(neutral):
            check(
                gate["neutral_rejection"] == (~neutral.answered).sum() / len(neutral),
                "Neutral mismatch",
            )
        print(f"{source}: {len(emotion)} six-label messages, {len(neutral)} neutral")
    print("PASS | Comment model checksums, selection and held-out comparisons verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RELEASE)
    try:
        verify(parser.parse_args().output)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
