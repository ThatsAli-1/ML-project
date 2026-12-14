"""Run from the project root with python -m everyday.experiment. No paper files change."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from src.evaluation import evaluate
from src.preprocessing import normalize

from .corpus import (
    CHECKSUMS,
    GO_REV,
    PROJECT,
    TARGETS,
    assert_disjoint,
    development,
    go_rows,
)
from .embeddings import embed
from .encoder import BASE, REV, digest
from .learning import (
    RECIPES,
    N,
    blocks,
    choices,
    combine,
    cross_validate,
    fit_svm,
    gate_stats,
    select_gate,
    select_recipe,
    vectorizers,
)

FEEL = r"\b(?:feel|feels|felt|feelings?)\b"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def key_hash(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def compare(rows):
    """Compute a paired comparison on six labels, plus a separate selective report."""
    result = {}
    for name, part in rows.groupby("source"):
        emotion = part[part.label < N]
        result[name] = {
            col: evaluate(emotion.label, emotion[col])
            for col in ["paper_svm", "mixed_words", "everyday"]
        }
        result[name]["slices"] = {}
        for group, sub in [
            ("no_feel", emotion[~emotion.has_feel]),
            ("feel", emotion[emotion.has_feel]),
            ("short", emotion[emotion.words <= 3]),
        ]:
            if len(sub):
                result[name]["slices"][group] = {
                    "n": len(sub),
                    **{m: int((sub.label == sub[m]).sum()) for m in ["paper_svm", "everyday"]},
                }
    return result


def check_paper_inputs():
    ref_path = PROJECT / "report_generation/submission_manifest.json"
    reference = json.loads(ref_path.read_text(encoding="utf-8"))
    checks = {**reference["artifact_sha256"], **reference["reference_only_sha256"]}
    for name in [
        "saved_models/linear_svm.joblib",
        "results/split_manifest.csv",
        "results/extensions_manifest.csv",
    ]:
        if digest(PROJECT / name) != checks[name]:
            raise ValueError(
                f"Restore the original paper file {name} before reproducing this comparison."
            )


def train(data, cache, output):
    print("Reading training data and reserving unseen rows.", flush=True)
    check_paper_inputs()
    fit, dev, kaggle_test, reserved = development(data, cache / "godata")
    assert_disjoint(fit, dev, kaggle_test)
    h = embed(fit.text, cache, "fit")
    cv = cross_validate(fit, h)
    choice = select_recipe(cv)
    cv.to_csv(output / "folds.csv", index=False)
    print("Selected by balanced domain macro-F1:", choice, flush=True)
    vecs = vectorizers(fit.text, bool(choice.char))
    x = blocks(vecs, fit.text, h)
    model = fit_svm(x, choice, fit.label)
    words_only = fit_svm(x, RECIPES[0], fit.label)
    del x
    dv = embed(dev.text, cache, "dev") if choice.semantic else None
    scores = model.decision_function(combine(blocks(vecs, dev.text, dv), choice))
    gate, sweep = select_gate(dev.label.to_numpy(), scores)
    sweep.to_csv(output / "thresholds.csv", index=False)
    print("Threshold from GoEmotions dev:", gate, flush=True)
    joblib.dump(
        {
            "vectorizers": vecs,
            "classifier": model,
            "recipe": choice,
            "threshold": gate,
            "labels": TARGETS,
        },
        output / "classifier.joblib",
        compress=3,
    )
    lock = {
        "recipe": choice.name,
        "threshold": gate,
        "labels": TARGETS,
        "model_sha256": digest(output / "classifier.joblib"),
        "kaggle_sha256": digest(data),
        "goemotions_commit": GO_REV,
        "goemotions_sha256": CHECKSUMS,
        "minilm_commit": REV,
        "python": platform.python_version(),
        "versions": {
            k: version(k)
            for k in ["scikit-learn", "numpy", "scipy", "pandas", "onnxruntime", "tokenizers"]
        },
        "train_counts": {k: len(v) for k, v in fit.groupby("source")},
        "development_rows": len(dev),
    }
    write_json(output / "selection.json", lock)
    # The classifiers and threshold are frozen before the first test prediction.
    test = go_rows(cache / "godata", "test", reserved | set(fit.key) | set(dev.key))
    assert_disjoint(fit, dev, kaggle_test, test)
    held = pd.concat([kaggle_test, test], ignore_index=True)
    paper = joblib.load(PROJECT / "saved_models/linear_svm.joblib")
    # Preserve the baseline input path even for Reddit markup.
    reddit_raw = (
        pd.read_csv(
            cache / "godata/test.tsv",
            sep="\t",
            quoting=3,
            keep_default_na=False,
            names=["text", "tag", "id"],
            dtype=str,
        )
        .set_index("id")
        .text
    )
    baseline_text = list(kaggle_test.text) + [normalize(reddit_raw.at[i]) for i in test.id]
    z = embed(held.text, cache, "test") if choice.semantic else None
    inputs = blocks(vecs, held.text, z)
    scores = model.decision_function(combine(inputs, choice))
    pred, lead = choices(scores)
    control, _ = choices(words_only.decision_function(inputs[0]))
    out = pd.DataFrame(
        {
            "source": held.source,
            "key_sha256": held.key.map(key_hash),
            "label": held.label,
            "has_feel": held.key.str.contains(FEEL),
            "words": held.key.str.split().str.len(),
            "paper_svm": paper.predict(baseline_text),
            "mixed_words": control,
            "everyday": pred,
            "lead": lead,
            "answered": lead > gate,
        }
    )
    out.to_csv(output / "predictions.csv", index=False)
    metrics = compare(out)
    for source, frame in out.groupby("source"):
        metrics[source]["selective"] = gate_stats(
            frame.label.to_numpy(), frame.everyday.to_numpy(), frame.lead.to_numpy(), gate
        )
        for col in ["paper_svm", "mixed_words", "everyday"]:
            r = metrics[source][col]
            print(
                source,
                col,
                "accuracy",
                round(r["accuracy"], 4),
                "macro-F1",
                round(r["macro_f1"], 4),
            )
        print("Selective", metrics[source]["selective"])
    write_json(output / "metrics.json", metrics)
    files = [
        "folds.csv",
        "thresholds.csv",
        "selection.json",
        "predictions.csv",
        "metrics.json",
        "classifier.joblib",
    ]
    write_json(output / "checksums.json", {name: digest(output / name) for name in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT / "data/text.csv")
    parser.add_argument("--cache", type=Path, default=BASE / ".cache")
    parser.add_argument("--output", type=Path, default=BASE / "rerun")
    args = parser.parse_args()
    if not args.dataset.is_file():
        parser.error("Missing Kaggle text.csv. Follow data/README.md first.")
    if args.output.resolve() in {
        (BASE / "release").resolve(),
        (PROJECT / "results").resolve(),
    }:
        parser.error("Preserve the reference results. Choose a new output directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        train(args.dataset, args.cache, args.output)


if __name__ == "__main__":
    main()
