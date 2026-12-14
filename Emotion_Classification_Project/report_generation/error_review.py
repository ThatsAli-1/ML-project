"""Explain four illustrative errors by additive LinearSVC decision-score differences."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_loader import LABELS
from src.models import MODEL_FILES
from src.preprocessing import normalize

# Hand-picked after evaluation for linguistic variety. These are not training inputs.
CASES = {
    137: "not at all useless",
    173698: "scared of feeling so excited",
    174030: "i get mad and my feelings get hurt",
    54482: "before an examn",
}


def review(root: Path, raw):
    pipeline = joblib.load(root / "saved_models" / MODEL_FILES["Linear SVM"])
    predictions = pd.read_csv(root / "results/predictions.csv").set_index("source_id")
    messages = raw.set_index("source_id")
    vectorizer, svm = pipeline.steps[0][1], pipeline.steps[1][1]
    vocabulary = vectorizer.get_feature_names_out()
    records = []
    for source_id, excerpt in CASES.items():
        text = normalize(messages.at[source_id, "text"])
        actual = int(predictions.at[source_id, "true_label"])
        pred = int(predictions.at[source_id, "Linear SVM"])
        if actual == pred or excerpt not in text or pipeline.predict([text])[0] != pred:
            raise ValueError(f"Review case {source_id} differs from the submitted experiment.")
        x = vectorizer.transform([text])
        contributions = x.data * (svm.coef_[pred, x.indices] - svm.coef_[actual, x.indices])
        intercept = float(svm.intercept_[pred] - svm.intercept_[actual])
        scores = svm.decision_function(x)[0]
        gap = float(scores[pred] - scores[actual])
        np.testing.assert_allclose(gap, intercept + contributions.sum(), atol=1e-12, rtol=0)
        terms = sorted(
            zip(vocabulary[x.indices], contributions.tolist()), key=lambda pair: -abs(pair[1])
        )
        records.append(
            dict(
                source_id=source_id,
                excerpt=excerpt,
                actual=LABELS[actual],
                predicted=LABELS[pred],
                margin=gap,
                intercept=intercept,
                contributions=dict(terms),
            )
        )
    return records


def check_review(root, raw):
    """Rebuild the post hoc examples and compare to the paper, allowing float roundoff."""
    actual = review(root, raw)
    stored = json.loads((root / "report_generation/qualitative.json").read_text(encoding="utf-8"))
    if len(actual) != len(stored):
        raise ValueError("Unexpected number of error examples")
    for a, b in zip(actual, stored):
        for key in ("source_id", "actual", "predicted", "excerpt"):
            if a[key] != b[key]:
                raise ValueError(f"Error analysis changed in {key}")
        for key in ("intercept", "margin"):
            np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-12)
        if a["contributions"].keys() != b["contributions"].keys():
            raise ValueError("Feature sets differ")
        for term, contribution in a["contributions"].items():
            np.testing.assert_allclose(contribution, b["contributions"][term], rtol=0, atol=1e-12)
