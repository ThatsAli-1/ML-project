"""Exercise the training pipeline, submitted model binaries and command line."""

import json
import re
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from predict import predict_emotion
from src.data_loader import LABELS, load_config
from src.models import MODEL_FILES, build_models
from src.preprocessing import normalize
from src.training import cross_validate, fit_predict

ROOT = Path(__file__).resolve().parents[1]


def test_fixed_feature_and_model_settings():
    models = build_models(load_config(ROOT))
    expected = {
        "Majority baseline": {"strategy": "most_frequent"},
        "Logistic Regression": {
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 1000,
            "l1_ratio": 0.0,
        },
        "Linear SVM": {
            "C": 1.0,
            "penalty": "l2",
            "loss": "squared_hinge",
            "multi_class": "ovr",
            "max_iter": 5000,
        },
        "Random Forest": {
            "n_estimators": 100,
            "criterion": "gini",
            "max_features": "sqrt",
            "max_depth": None,
            "min_samples_leaf": 1,
            "n_jobs": 2,
        },
    }
    assert set(models) == set(expected) == set(MODEL_FILES)
    for name, pipeline in models.items():
        assert isinstance(pipeline, Pipeline)
        vectorizer = pipeline.named_steps["tfidf"]
        assert isinstance(vectorizer, TfidfVectorizer)
        assert vectorizer.ngram_range == (1, 2)
        assert vectorizer.max_features == 20000 and vectorizer.min_df == 2
        assert vectorizer.sublinear_tf and vectorizer.smooth_idf and vectorizer.use_idf
        assert vectorizer.norm == "l2" and vectorizer.stop_words is None
        assert vectorizer.build_analyzer()("I am not") == ["am", "not", "am not"]
        params = pipeline.named_steps["classifier"].get_params()
        if name != "Majority baseline":
            assert params["class_weight"] == "balanced" and params["random_state"] == 42
        for param, value in expected[name].items():
            assert params[param] == value


@pytest.mark.parametrize("name", list(MODEL_FILES))
def test_fit_sees_only_its_training_rows(monkeypatch, name):
    # Each six-row block shares a word. It must disappear when that block
    # is used for validation, even though it easily exceeds min_df.
    words = ["alpha", "beta", "gamma", "delta", "epsilon"]
    train = pd.DataFrame(
        {
            "text": [f"{word} {label}" for word in words for label in LABELS],
            "label": list(range(6)) * len(words),
        }
    )
    test = pd.DataFrame({"text": ["holdout one", "holdout two"], "label": [0, 1]})
    blocks = np.repeat(np.arange(len(words)), 6)
    folds = [(np.flatnonzero(blocks != i), np.flatnonzero(blocks == i)) for i in range(5)]

    fits, classifiers = [], []
    original = TfidfVectorizer.fit_transform
    original_pipeline_fit = Pipeline.fit

    def record_fit(self, raw_documents, y=None):
        documents = list(raw_documents)
        fits.append((self, documents))
        return original(self, documents, y)

    def record_pipeline_fit(self, *args, **kwargs):
        classifiers.append(self.named_steps["classifier"])
        return original_pipeline_fit(self, *args, **kwargs)

    monkeypatch.setattr(TfidfVectorizer, "fit_transform", record_fit)
    monkeypatch.setattr(Pipeline, "fit", record_pipeline_fit)
    pipeline = build_models(load_config(ROOT))[name]
    scores = cross_validate(pipeline, train, folds)
    assert len(scores) == len(fits) == 5
    assert len({id(vectorizer) for vectorizer, _ in fits}) == 5
    for (vectorizer, documents), (fit, _), excluded in zip(fits, folds, words):
        assert documents == train.iloc[fit].text.tolist()
        assert excluded not in vectorizer.vocabulary_
        # In 24 training documents, "sadness" appears four times.
        column = vectorizer.vocabulary_["sadness"]
        assert vectorizer.idf_[column] == pytest.approx(1 + np.log(25 / 5))

    predicted, fit_time, predict_time = fit_predict(pipeline, train, test)
    assert len(fits) == len(classifiers) == 6
    assert len({id(estimator) for estimator in classifiers}) == 6
    assert len({id(vectorizer) for vectorizer, _ in fits}) == 6
    vectorizer, documents = fits[-1]
    assert documents == train.text.tolist()
    assert "holdout" not in vectorizer.vocabulary_
    assert len(predicted) == len(test) and set(predicted) <= set(range(6))
    assert fit_time >= 0 and predict_time >= 0


@pytest.mark.parametrize("name", list(MODEL_FILES))
def test_load_submitted_pipeline_and_predict(name):
    model = joblib.load(ROOT / "saved_models" / MODEL_FILES[name])
    predictions = model.predict(["i feel quite happy", "this is alarming"])
    assert isinstance(model, Pipeline)
    assert model.classes_.tolist() == list(range(6))
    assert len(predictions) == 2 and set(predictions) <= set(range(6))


def test_prediction_rejects_empty_text_before_model_use():
    with pytest.raises(ValueError, match="English letters"):
        predict_emotion(None, "@only 123! https://example.org/words")


def test_prediction_interface_matches_selected_pipeline():
    results = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    model = joblib.load(ROOT / "saved_models" / MODEL_FILES[results["selected_model"]])
    # Mentions and URLs contain misleading emotional cues if cleaning is omitted.
    messages = [
        "@angry @hateful @furious I am #happy about my exam!",
        "I feel so afraid. https://example.org/sad/depressed/gloomy",
    ]
    predictions = model.predict([normalize(text) for text in messages])
    labels = [LABELS[number] for number in predictions]
    command = [sys.executable, str(ROOT / "predict.py")]
    options = dict(cwd=ROOT, check=True, text=True, capture_output=True, timeout=60)
    single = subprocess.run(command + ["--text", messages[0]], **options)
    interactive = subprocess.run(
        command + ["--interactive"], input="\n".join(messages) + "\n:quit\n", **options
    )
    for result, expected in [(single, labels[:1]), (interactive, labels)]:
        emotions = re.findall(r"\b(" + "|".join(LABELS) + r")\b", result.stdout.lower())
        assert emotions == expected
        assert "%" not in result.stdout


def test_saved_pipeline_handles_raw_input_and_shows_matched_terms():
    from predict import load_selected, matched_terms

    model = load_selected()
    message = "@angry I feel #HAPPY! https://example.com/terrified"
    raw = model["tfidf"].transform([message])
    cleaned = model["tfidf"].transform([normalize(message)])
    assert (raw != cleaned).nnz == 0
    assert model["tfidf"].preprocessor is normalize
    terms = matched_terms(model, message)
    assert "happy" in terms and "angry" not in terms and "terrified" not in terms


def test_no_word_evidence_is_flagged_without_changing_the_label(capsys):
    from predict import load_selected, show_prediction

    model = load_selected()
    text = "zzzzxyzzqzz"
    assert model["tfidf"].transform([text]).nnz == 0
    show_prediction(model, text)
    output = capsys.readouterr().out
    assert "no terms matched" in output
    assert f"Predicted emotion: {predict_emotion(model, text)}" in output


def test_select_model_uses_training_scores_and_leaves_candidates_unfitted(monkeypatch):
    from src import training

    config = load_config(ROOT)
    training_rows, folds = object(), object()
    scores = iter(([0.1] * 5, [0.8] * 5, [0.5] * 5, [0.4] * 5))

    def validation_only(pipeline, rows, indices):
        assert rows is training_rows and indices is folds
        return next(scores)

    monkeypatch.setattr(training, "cross_validate", validation_only)
    selected, pipelines, results = training.select_model(training_rows, folds, config)
    assert selected == "Logistic Regression"
    assert results[selected]["cv_mean"] == pytest.approx(0.8)
    assert all(not hasattr(model["tfidf"], "vocabulary_") for model in pipelines.values())
