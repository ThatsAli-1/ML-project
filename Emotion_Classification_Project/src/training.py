"""Make one ordered split for all models and select by training CV only."""

from hashlib import sha256
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .data_loader import LABELS
from .evaluation import evaluate
from .models import build_models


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
    """Clone and fit the whole pipeline independently inside each training fold."""
    scorer = make_scorer(
        f1_score, average="macro", labels=list(range(len(LABELS))), zero_division=0
    )
    return cross_val_score(
        pipeline, train.text, train.label, cv=folds, scoring=scorer, error_score="raise", n_jobs=1
    ).tolist()


def select_model(train, folds, config):
    """Rank the fixed candidates without access to any held-out rows."""
    pipelines = build_models(config)
    validation = {}
    for name, pipeline in pipelines.items():
        scores = cross_validate(pipeline, train, folds)
        validation[name] = {
            "cv_mean": float(np.mean(scores)),
            "cv_std": float(np.std(scores)),
            "cv_scores": scores,
        }
        print(f"{name} CV macro-F1 {np.mean(scores):.6f}", flush=True)
    winner = max(validation, key=lambda name: validation[name]["cv_mean"])
    return winner, pipelines, validation


def fit_predict(pipeline, train, test):
    start = perf_counter()
    pipeline.fit(train.text, train.label)
    end_fit = perf_counter()
    prediction = pipeline.predict(test.text)
    return prediction, end_fit - start, perf_counter() - end_fit


def evaluate_holdout(pipelines, train, test):
    """Fit once on the entire training partition and score the common holdout."""
    predictions = pd.DataFrame({"source_id": test.source_id, "true_label": test.label})
    timings = []
    results = {}
    for name, pipeline in pipelines.items():
        pred, fit_s, predict_s = fit_predict(pipeline, train, test)
        timings.append({"model": name, "fit_seconds": fit_s, "predict_seconds": predict_s})
        predictions[name] = pred
        results[name] = evaluate(test.label, pred)
        print(f"{name} test macro-F1 {results[name]['macro_f1']:.6f}", flush=True)
    return results, predictions, timings
