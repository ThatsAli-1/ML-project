"""Paired, held-out Linear SVM comparisons outside the primary experiment."""

import pandas as pd
from sklearn.model_selection import train_test_split

from .data_loader import LABELS
from .evaluation import evaluate
from .models import build_models


def _split(rows, size, seed):
    """Draw a stratified subset and return the unused rows as a separate pool."""
    return train_test_split(rows, train_size=size, stratify=rows["label"], random_state=seed)


def _evaluate_seed(training, holdout, seed, config):
    """Use nested training subsets and one common test set for the four fits."""
    half, _ = _split(training, len(training) // 2, seed)
    quarter, _ = _split(half, len(half) // 2, seed)
    columns = ["source_id", "label"]
    members = training[columns].assign(seed=seed, split="train")
    predictions = holdout[columns].assign(seed=seed, split="test")
    scores = []
    for subset in (quarter, half, training):
        size = len(subset)
        # Keep training rows in their original draw order at every size.
        mask = training["source_id"].isin(subset["source_id"])
        members[f"train_{size}"] = mask.astype(int)
        predictions[f"train_{size}"] = 0
        fit_rows = training.loc[mask]
        weights = ("balanced", "none") if size == len(training) else ("balanced",)
        for weight in weights:
            pipeline = build_models(config)["Linear SVM"]
            if weight == "none":
                pipeline.set_params(classifier__class_weight=None)
            pipeline.fit(fit_rows["text"], fit_rows["label"])
            predicted = pipeline.predict(holdout["text"])
            predictions[f"pred_{size}_{weight}"] = pd.array(predicted, dtype="Int64")
            metrics = evaluate(holdout["label"], predicted)
            scores.append(
                {
                    "seed": seed,
                    "train_size": size,
                    "weight": weight,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "macro_precision": metrics["macro_precision"],
                    "macro_recall": metrics["macro_recall"],
                    **{f"f1_{name}": metrics["per_class"][name]["f1"] for name in LABELS},
                }
            )

    manifest = pd.concat([members, predictions], ignore_index=True)
    order = ["seed", "source_id", "label", "split"]
    return scores, manifest[order + [c for c in manifest if c not in order]]


def run_extensions(clean, train, test, config, root):
    """Vary samples, training size and weighting while keeping model seed fixed."""
    seeds = config["extension_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide a nonempty list of distinct extension seeds.")
    if not clean["source_id"].is_unique or not clean["text"].is_unique:
        raise ValueError("Extensions require unique source IDs and normalized texts.")

    primary_ids = pd.concat([train["source_id"], test["source_id"]])
    pool = clean.loc[~clean["source_id"].isin(primary_ids)]
    scores, manifests = [], []
    for seed in seeds:
        # Each new sample comes from the previous draw's unused complement.
        sample, pool = _split(pool, config["sample_size"], seed)
        training, holdout = _split(sample, config["train_size"], seed)
        rows, manifest = _evaluate_seed(training, holdout, seed, config)
        scores.extend(rows)
        manifests.append(manifest)

    membership = pd.concat(manifests, ignore_index=True)
    if not membership["source_id"].is_unique or membership["source_id"].isin(primary_ids).any():
        raise ValueError("Record overlap detected between experimental samples.")
    results = root / "results"
    summary = pd.DataFrame(scores)
    summary.to_csv(results / "extensions.csv", index=False, lineterminator="\n")
    membership.to_csv(results / "extensions_manifest.csv", index=False, lineterminator="\n")
    return summary
