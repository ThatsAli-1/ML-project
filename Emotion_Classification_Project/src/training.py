"""Make one ordered split for all models and select by training CV only."""

from hashlib import sha256
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data_loader import LABELS
from .evaluation import evaluate
from .models import MODEL_FILES, build_models


def make_split(clean, config):
    seed = config["seed"]
    sample, _ = train_test_split(
        clean, train_size=config["sample_size"], random_state=seed, stratify=clean.label
    )
    train, test = train_test_split(
        sample, train_size=config["train_size"], random_state=seed, stratify=sample.label
    )
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    if set(train.text).intersection(test.text):
        raise ValueError("Normalized text leakage between training and test sets.")
    splitter = StratifiedKFold(n_splits=config["folds"], shuffle=True, random_state=seed)
    folds = list(splitter.split(train.text, train.label))
    return train, test, folds


def split_manifest(train, test, folds):
    """Record actual order and each training row's validation fold (0 for test)."""
    val_fold = np.zeros(len(train), dtype=int)
    for number, (_, valid) in enumerate(folds, start=1):
        val_fold[valid] = number
    combined = pd.concat(
        [train.assign(split="train", fold=val_fold), test.assign(split="test", fold=0)],
        ignore_index=True,
    )
    combined["text_sha256"] = combined.text.map(lambda s: sha256(s.encode("utf-8")).hexdigest())
    return combined[["source_id", "label", "split", "fold", "text_sha256"]]


def cross_validate(pipeline, train, folds):
    scores = []
    for fit_idx, valid_idx in folds:
        fit, valid = train.iloc[fit_idx], train.iloc[valid_idx]
        fitted = clone(pipeline).fit(fit.text, fit.label)
        prediction = fitted.predict(valid.text)
        scores.append(
            float(
                f1_score(
                    valid.label,
                    prediction,
                    average="macro",
                    labels=list(range(len(LABELS))),
                    zero_division=0,
                )
            )
        )
    return scores


def fit_predict(pipeline, train, test):
    start = perf_counter()
    pipeline.fit(train.text, train.label)
    end_fit = perf_counter()
    prediction = pipeline.predict(test.text)
    return prediction, end_fit - start, perf_counter() - end_fit


def run_primary(train, test, folds, config, root):
    models = build_models(config)
    results = {}
    for name, pipeline in models.items():
        scores = cross_validate(pipeline, train, folds)
        results[name] = dict(
            cv_mean=float(np.mean(scores)), cv_std=float(np.std(scores)), cv_scores=scores
        )
        print(f"{name} CV macro-F1 {np.mean(scores):.6f}", flush=True)
    winner = max(models, key=lambda name: results[name]["cv_mean"])
    print(f"CV selection: {winner}", flush=True)
    predictions = pd.DataFrame({"source_id": test.source_id, "true_label": test.label})
    timings = []
    for name, pipeline in models.items():
        pred, fit_s, predict_s = fit_predict(pipeline, train, test)
        timings.append(dict(model=name, fit_seconds=fit_s, predict_seconds=predict_s))
        predictions[name] = pred
        results[name].update(evaluate(test.label, pred))
        joblib.dump(pipeline, root / "saved_models" / MODEL_FILES[name], compress=3)
        print(f"{name} test macro-F1 {results[name]['macro_f1']:.6f}", flush=True)
    return results, winner, predictions, timings
