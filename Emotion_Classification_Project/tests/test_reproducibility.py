"""Repeat a small seeded run and check identities in the submitted artifacts."""

from itertools import islice, product
import json
from pathlib import Path
from string import ascii_lowercase

import pandas as pd
import pytest

from src.data_loader import LABELS, load_config, sha256
from src.evaluation import evaluate
from src.models import build_models
from src.preprocessing import clean_data
from src.training import cross_validate, fit_predict, make_split, split_manifest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_identical_seed_repeats_split_folds_and_predictions():
    # Unique alphabetic endings survive normalization. Some cues are ambiguous.
    tokens = islice(product(ascii_lowercase, repeat=2), 180)
    raw = pd.DataFrame(
        {
            "source_id": range(180),
            "text": [
                f"I feel {LABELS[(i + i // 20) % 6]} {a}{b}!" for i, (a, b) in enumerate(tokens)
            ],
            "label": list(range(6)) * 30,
        }
    )
    config = dict(load_config(ROOT), sample_size=120, train_size=90)

    def execute():
        clean, _ = clean_data(raw)
        train, test, folds = make_split(clean, config)
        manifest = split_manifest(train, test, folds)
        models = build_models(config)
        scores = cross_validate(models["Linear SVM"], train, folds)
        predictions = {}
        for name, pipeline in models.items():
            predicted, _, _ = fit_predict(pipeline, train, test)
            predictions[name] = list(predicted)
        return manifest, scores, predictions

    first, second = execute(), execute()
    pd.testing.assert_frame_equal(first[0], second[0])
    assert first[1:] == second[1:]


def test_submitted_split_and_predictions_agree():
    metadata = json.loads((RESULTS / "run_metadata.json").read_text(encoding="utf-8"))
    path = RESULTS / "split_manifest.csv"
    assert metadata["split_sha256"] == sha256(path)
    rows = pd.read_csv(path)
    assert len(rows) == 20000 and rows.source_id.is_unique and rows.text_sha256.is_unique
    test = rows.loc[rows.split == "test"]
    train = rows.loc[rows.split == "train"]
    assert len(test) == 4000 and test.fold.eq(0).all()
    assert train.fold.value_counts().to_dict() == dict.fromkeys(range(1, 6), 3200)
    predictions = pd.read_csv(RESULTS / "predictions.csv")
    assert predictions.source_id.tolist() == test.source_id.tolist()
    assert predictions.true_label.tolist() == test.label.tolist()

    summary = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    models = summary["models"]
    assert summary["selected_model"] == max(models, key=lambda m: models[m]["cv_mean"])
    for name, scores in models.items():
        measured = evaluate(predictions.true_label, predictions[name])
        assert measured["confusion_matrix"] == scores["confusion_matrix"]
        assert measured["macro_f1"] == pytest.approx(scores["macro_f1"])


def test_extension_samples_disjoint_and_training_sizes_nested():
    primary = pd.read_csv(RESULTS / "split_manifest.csv")
    extra = pd.read_csv(RESULTS / "extensions_manifest.csv")
    assert extra.source_id.is_unique
    assert set(extra.source_id).isdisjoint(primary.source_id)
    assert set(extra.seed) == set(load_config(ROOT)["extension_seeds"])
    for _, sample in extra.groupby("seed"):
        train = sample.loc[sample.split == "train"]
        test = sample.loc[sample.split == "test"]
        assert len(train) == 16000 and len(test) == 4000
        previous = set()
        for size in [4000, 8000, 16000]:
            current = set(sample.loc[sample[f"train_{size}"] == 1, "source_id"])
            assert previous < current <= set(train.source_id)
            assert len(current) == size
            previous = current
