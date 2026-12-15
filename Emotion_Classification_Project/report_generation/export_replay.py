"""Export checked, portable numbers for the single CS-415 notebook.

Run only on a verified copy in the reference environment. Regenerates the
out-of-fold predictions for the recorded training folds without modifying any
paper result or fitted model. No raw posts or Python objects go in the export.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_config, load_source, sha256
from src.models import MODEL_FILES, build_models
from src.preprocessing import clean_data
from src.training import make_split, split_manifest

RESULTS = ROOT / "results"
REFERENCE = Path(__file__).with_name("submission_manifest.json")


def export(path):
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    for group in ("artifact_sha256", "reference_only_sha256"):
        for file, expected in ref[group].items():
            if sha256(ROOT / file) != expected:
                raise ValueError(f"Changed reference file: {file}")
    config = load_config(ROOT)
    if config != ref["config"]:
        raise ValueError("Different configuration")
    raw, digest = load_source(ROOT / "data/text.csv", config)
    clean, audit = clean_data(raw)
    train, test, folds = make_split(clean, config)
    membership = split_manifest(train, test, folds)
    pd.testing.assert_frame_equal(
        membership, pd.read_csv(RESULTS / "split_manifest.csv")
    )
    metrics = ref["metrics"]
    names = list(MODEL_FILES)
    selected = metrics["selected_model"]
    if (
        digest != ref["dataset_sha256"]
        or metrics["audit"] != audit
        or selected != "Linear SVM"
    ):
        raise ValueError("Expected the submitted corpus and model")
    oof = np.full((len(train), len(names)), -1, dtype=np.int8)
    arrays = {}
    # Each vocabulary is learned from its own training partition only.
    for number, (fit, valid) in enumerate(folds):
        for j, (name, pipeline) in enumerate(build_models(config).items()):
            pipeline.fit(train.text.iloc[fit], train.label.iloc[fit])
            pred = pipeline.predict(train.text.iloc[valid])
            score = f1_score(
                train.label.iloc[valid], pred, average="macro", zero_division=0
            )
            if score != metrics["models"][name]["cv_scores"][number]:
                raise ValueError(f"{name} fold {number + 1} differs: {score}")
            oof[valid, j] = pred
            if number == 0 and name == selected:
                arrays["fold_terms"] = (
                    pipeline["tfidf"].get_feature_names_out().astype(str)
                )
            print(f"Fold {number + 1} {name} {score:.8f}", flush=True)
    if (oof < 0).any():
        raise ValueError("Missing validation prediction")

    saved = joblib.load(ROOT / "saved_models" / MODEL_FILES[selected])
    vec, svm = saved["tfidf"], saved["classifier"]
    predictions = pd.read_csv(RESULTS / "predictions.csv")
    np.testing.assert_array_equal(test.source_id, predictions.source_id)
    np.testing.assert_array_equal(test.label, predictions.true_label)
    np.testing.assert_array_equal(saved.predict(test.text), predictions[selected])
    np.testing.assert_array_equal(svm.classes_, np.arange(6))
    cues = test.text.str.contains(r"\b(?:feel|feels|felt|feelings?)\b").to_numpy()
    meta = {
        "dataset_sha256": digest,
        "split_sha256": ref["split_sha256"],
        "config": config,
        "metrics": metrics,
        "names": names,
        "profile": ref["profile"],
        "timings": ref["timings"],
        "wording": ref["wording"],
        "history": ref["historical"]["models"],
        "errors": [
            {key: r[key] for key in ("source_id", "excerpt", "actual", "predicted")}
            for r in ref["qualitative"]
        ],
    }
    arrays.update(
        meta=np.array(json.dumps(meta, allow_nan=False)),
        source_id=membership.source_id.to_numpy(np.int32),
        label=membership.label.to_numpy(np.int8),
        fold=membership.fold.to_numpy(np.int8),
        oof=oof,
        test_predictions=predictions[names].to_numpy(np.int8),
        cue=cues,
        terms=vec.get_feature_names_out().astype(str),
        idf=vec.idf_,
        weights=svm.coef_,
        intercept=svm.intercept_,
    )
    if any(a.dtype.hasobject for a in arrays.values()):
        raise ValueError("Object arrays are not portable")
    with path.open("xb") as out:
        np.savez_compressed(out, **arrays)
    print(path.name, sha256(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New .npz path")
    with threadpool_limits(limits=1, user_api="blas"):
        export(parser.parse_args().output)
