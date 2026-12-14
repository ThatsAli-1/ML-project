"""Check the paper's numerical inputs without refitting the classifiers.

Only use trusted project copies. Reading a joblib pipeline can execute Python code.
This program writes results/verification_report.txt, never the reference manifest.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from report_generation.error_review import check_review
from report_generation.social_evidence import read_evidence
from report_generation.vocabulary import inspect_cutoff
from src.data_loader import LABELS, load_config, load_data, profile, sha256
from src.feature_extraction import make_vectorizer
from src.models import MODEL_FILES, build_models
from src.preprocessing import clean_data
from src.reporting import compare
from src.training import make_split, split_manifest

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PAPER = ROOT / "report_generation"
MANIFEST = PAPER / "submission_manifest.json"

# These files carry the deterministic inputs and findings of the study.
STABLE = [
    "metrics.json",
    "model_comparison.csv",
    "class_metrics.csv",
    "cross_validation.csv",
    "predictions.csv",
    "split_manifest.csv",
    "dataset_audit.csv",
    "distribution.csv",
    "milestone_comparison.csv",
    "data_profile.json",
    "extensions.csv",
    "extensions_manifest.csv",
]
FIGURES = """
    class_original class_cleaned preprocessing split_distribution accuracy macro_f1
    macro_scores cv_performance per_class milestone_comparison workflow class_retention
    confusion_majority_baseline confusion_logistic_regression confusion_linear_svm
    confusion_random_forest confusion_all
""".split()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv(name):
    # Keep the exact floats that pandas wrote, even near rounding boundaries.
    return pd.read_csv(RESULTS / name, float_precision="round_trip")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def differences(actual, expected, field, tolerance=0):
    """Find the specific changed fields, including individual confusion cells."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(actual) | set(expected)):
            if key not in actual:
                yield f"{field}.{key} missing"
            elif key not in expected:
                yield f"{field}.{key} unexpected"
            else:
                yield from differences(actual[key], expected[key], f"{field}.{key}", tolerance)
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            yield f"{field} has {len(actual)} entries, expected {len(expected)}"
        for i, (value, target) in enumerate(zip(actual, expected)):
            yield from differences(value, target, f"{field}[{i}]", tolerance)
    elif tolerance and isinstance(expected, float) and type(actual) in (float, int):
        if not abs(actual - expected) <= tolerance:
            yield f"{field} expected {expected!r}, found {actual!r}"
    elif type(actual) is not type(expected) or actual != expected:
        yield f"{field} expected {expected!r}, found {actual!r}"


def check(actual, expected, field, tolerance=0):
    changes = list(differences(actual, expected, field, tolerance))
    if changes:
        raise ValueError("\n".join(changes))


def recount(truth, predicted):
    """Recalculate all test metrics directly from counts, independently of src.evaluation."""
    n = len(LABELS)
    require(len(truth) > 0 and len(truth) == len(predicted), "Invalid prediction count")
    for values in (truth, predicted):
        require(np.isin(values, np.arange(n)).all(), "Invalid label in predictions")
    matrix = np.zeros((n, n), dtype=int)
    np.add.at(matrix, (np.asarray(truth, int), np.asarray(predicted, int)), 1)
    require(matrix.sum() == len(truth), "Confusion matrix total differs from test size")
    support, called = matrix.sum(axis=1), matrix.sum(axis=0)
    correct = matrix.diagonal()
    scores = {
        "precision": correct / np.maximum(1, called),
        "recall": correct / np.maximum(1, support),
        "f1": 2 * correct / np.maximum(1, support + called),
    }
    metrics = {
        "accuracy": float(correct.sum() / len(truth)),
        "confusion_matrix": matrix.tolist(),
        "per_class": {},
    }
    for key, values in scores.items():
        metrics["macro_" + key] = float(values.mean())
        metrics["weighted_" + key] = float(np.average(values, weights=support))
    for i, emotion in enumerate(LABELS):
        row = {key: float(values[i]) for key, values in scores.items()}
        metrics["per_class"][emotion] = {**row, "support": int(support[i])}
    return metrics


def check_data(dataset, config, metrics):
    """Reconstruct row identities and training-only validation folds from the CSV."""
    raw = load_data(dataset)
    check(len(raw), config["expected_records"], "raw rows")
    check(read_json(RESULTS / "data_profile.json"), profile(raw), "input profile")
    check_review(ROOT, raw)
    clean, audit = clean_data(raw)
    check(audit, metrics["audit"], "audit")
    check(csv("dataset_audit.csv").set_index("stage")["count"].to_dict(), audit, "audit CSV")
    check(
        csv("distribution.csv").to_dict("list"),
        {"emotion": LABELS, **metrics["distribution"]},
        "distribution CSV",
    )
    train, test, folds = make_split(clean, config)
    check(len(train), config["train_size"], "train size")
    check(len(test), config["sample_size"] - len(train), "test size")
    require(clean.text.is_unique, "Repeated normalized texts in cleaned data")
    require(set(train.text).isdisjoint(test.text), "Normalized train/test overlap")
    check(len(folds), config["folds"], "fold count")
    seen = np.zeros(len(train), dtype=int)
    for fit, val in folds:
        indices = np.sort(np.concatenate([fit, val]))
        require(
            np.array_equal(indices, np.arange(len(train))), "Invalid train/validation partition"
        )
        seen[val] += 1
    require((seen == 1).all(), "Each training row must be validated exactly once")
    pd.testing.assert_frame_equal(
        csv("split_manifest.csv"),
        split_manifest(train, test, folds),
        check_exact=True,
        check_dtype=False,
    )
    for name, frame in zip(("original", "retained", "train", "test"), (raw, clean, train, test)):
        counts = [int((frame.label == k).sum()) for k in range(len(LABELS))]
        check(counts, metrics["distribution"][name], f"distribution.{name}")
    return clean, train, test


def check_models(metrics, train, test, config):
    """Compare CSVs, saved pipeline predictions, independent arithmetic and CV selection."""
    check(metrics["labels"], LABELS, "label order")
    check(sorted(metrics["models"]), sorted(MODEL_FILES), "models")
    predictions = csv("predictions.csv")
    check(list(predictions), ["source_id", "true_label", *MODEL_FILES], "prediction columns")
    check(predictions.source_id.tolist(), test.source_id.tolist(), "test source IDs")
    check(predictions.true_label.tolist(), test.label.tolist(), "test labels")
    cv, summary, classes = map(
        csv, ["cross_validation.csv", "model_comparison.csv", "class_metrics.csv"]
    )
    timings = csv("timings.csv")
    check(sorted(timings.model), sorted(MODEL_FILES), "timing rows")
    times = timings[["fit_seconds", "predict_seconds"]].to_numpy()
    require(np.isfinite(times).all() and (times >= 0).all(), "Invalid timings")
    check(sorted(summary.model), sorted(MODEL_FILES), "summary models")
    check(len(classes), len(MODEL_FILES) * len(LABELS), "class rows")
    check(len(cv), len(MODEL_FILES) * config["folds"], "CV rows")
    means = {}
    lines = []
    # Fit a new vectorizer on the training texts only to audit each saved pipeline.
    features = make_vectorizer(config).fit(train.text)
    check(
        inspect_cutoff(train, features),
        read_json(PAPER / "vocabulary_audit.json"),
        "training vocabulary cutoff",
    )
    lines.append("Training vocabulary cutoff and tied-term counts verified.")
    expected_models = build_models(config)
    for name, filename in MODEL_FILES.items():
        records = cv[cv.model == name].sort_values("fold")
        check(records.fold.tolist(), list(range(1, config["folds"] + 1)), name + " folds")
        scores = records.macro_f1.to_numpy()
        require(((scores >= 0) & (scores <= 1)).all(), f"Invalid CV scores for {name}")
        means[name] = float(scores.mean())
        counts = recount(predictions.true_label, predictions[name])
        counts.update(
            cv_scores=scores.tolist(), cv_mean=means[name], cv_std=float(scores.std(ddof=0))
        )
        # Only the independent arithmetic allows machine-level rounding.
        # The numerical results themselves must equal the paper manifest exactly.
        check(metrics["models"][name], counts, name, tolerance=1e-15)
        row = {k: v for k, v in counts.items() if isinstance(v, float)}
        check(summary.set_index("model").loc[name].to_dict(), row, name + " summary", 1e-15)
        detail = classes[classes.model == name].set_index("emotion").drop(columns="model")
        check(detail.to_dict("index"), counts["per_class"], name + " per class", 1e-15)
        pipeline = joblib.load(ROOT / "saved_models" / filename)
        for step in ("tfidf", "classifier"):
            expected = expected_models[name][step]
            require(type(pipeline[step]) is type(expected), f"{name} has unexpected {step} type")
            require(
                pipeline[step].get_params() == expected.get_params(),
                f"{name} {step} settings differ",
            )
        require(
            pipeline["tfidf"].vocabulary_ == features.vocabulary_, f"{name} vocabulary mismatch"
        )
        require(
            np.allclose(pipeline["tfidf"].idf_, features.idf_, rtol=1e-14, atol=0),
            f"{name} IDF differs from training-only values",
        )
        check(
            pipeline.predict(test.text).tolist(), predictions[name].tolist(), name + " predictions"
        )
        correct = int(np.trace(counts["confusion_matrix"]))
        lines.append(
            f"{name} | {correct}/{len(test)} correct | macro-F1 {counts['macro_f1']:.4f}"
            f" | CV {means[name]:.4f} ± {counts['cv_std']:.4f}"
        )
    check(
        metrics["selected_model"], max(means, key=means.get), "selected model by mean CV macro-F1"
    )
    return lines


def check_extensions(clean, primary_ids, extension_rows, config):
    """Check the sensitivity experiments against their disjoint held-out predictions."""
    records = csv("extensions_manifest.csv")
    require(records.source_id.is_unique, "Repeated extension source ID")
    require(set(records.source_id).isdisjoint(primary_ids), "Extension uses primary rows")
    check(
        records.label.tolist(),
        clean.set_index("source_id").loc[records.source_id, "label"].tolist(),
        "extension labels",
    )
    check(records.seed.unique().tolist(), config["extension_seeds"], "extension seeds")
    n = config["train_size"]
    variants = [(n // 4, "balanced"), (n // 2, "balanced"), (n, "balanced"), (n, "none")]
    planned = [
        (seed, size, weight) for seed in config["extension_seeds"] for size, weight in variants
    ]
    check([(r["seed"], r["train_size"], r["weight"]) for r in extension_rows], planned, "variants")
    for row in extension_rows:
        part = records[records.seed == row["seed"]]
        size, weight = row["train_size"], row["weight"]
        flags = part[f"train_{size}"]
        pred = part[f"pred_{size}_{weight}"]
        held = part.split == "test"
        check(len(part), config["sample_size"], "extension sample size")
        check(int((~held).sum()), n, "extension training size")
        require((part.split.isin(["train", "test"])).all(), "Invalid extension split")
        require(
            flags.isin([0, 1]).all() and flags.sum() == size and not flags[held].any(),
            "Invalid extension training membership",
        )
        require(pred[~held].isna().all(), "Extension predictions outside holdout")
        measured = recount(part.label[held], pred[held])
        values = {
            key: measured[key]
            for key in ("accuracy", "macro_f1", "macro_precision", "macro_recall")
        }
        values.update(
            {"f1_" + label: entry["f1"] for label, entry in measured["per_class"].items()}
        )
        name = f"extension {row['seed']}/{size}/{weight}"
        check({k: row[k] for k in values}, values, name, 1e-15)


def hashes(paths):
    return {name: sha256(ROOT / name) for name in paths}


def verify(dataset, reference, strict=False):
    """Return a summary only after all mandatory checks have completed."""
    stable = ["results/" + name for name in STABLE]
    check(sorted(reference["artifact_sha256"]), sorted(stable), "manifest files")
    variable = reference["reference_only_sha256"]
    required = [
        "results/" + name for name in ("run_metadata.json", "reproducibility.md", "timings.csv")
    ]
    required += [f"saved_models/{name}" for name in MODEL_FILES.values()]
    required += [f"figures/{name}.{ext}" for name in FIGURES for ext in ("png", "pdf")]
    require(set(required) <= set(variable), "Missing run-dependent checksums in manifest")
    for name in stable + list(variable):
        path = ROOT / name
        require(path.is_file() and path.stat().st_size, f"Required file missing or empty: {name}")
    require(dataset.is_file(), "Dataset missing. Follow data/README.md or provide --dataset.")
    config = load_config(ROOT)
    metadata = read_json(RESULTS / "run_metadata.json")
    metrics = read_json(RESULTS / "metrics.json")
    historical = read_json(PAPER / "milestone.json")
    check(config, reference["config"], "config")
    check(metadata["config"], config, "metadata.config")
    check(metadata["experiment"], config["experiment"], "experiment name")
    check(metadata["source"], config["source"], "dataset source")
    check(sha256(dataset), reference["dataset_sha256"], "dataset SHA-256")
    check(config["dataset_sha256"], reference["dataset_sha256"], "config.dataset_sha256")
    check(sha256(RESULTS / "split_manifest.csv"), reference["split_sha256"], "split SHA-256")
    for key in ("dataset_sha256", "split_sha256"):
        check(metadata[key], reference[key], "metadata." + key)
    check(metrics, reference["metrics"], "paper")
    check(read_json(PAPER / "qualitative.json"), reference["qualitative"], "error review")
    check(read_json(RESULTS / "data_profile.json"), reference["profile"], "paper.data_profile")
    ids = {
        name: group.source_id.tolist() for name, group in csv("split_manifest.csv").groupby("split")
    }
    check(ids, reference["split_ids"], "ordered split IDs")
    check(historical, reference["historical"], "historical")
    extensions = csv("extensions.csv").to_dict("records")
    check(extensions, reference["extensions"], "paper.extensions")
    if strict:
        check(hashes(variable), variable, "archived bytes")
        check(csv("timings.csv").to_dict("records"), reference["timings"], "archived timings")
    clean, train, test = check_data(dataset, config, metrics)
    lines = [
        f"Dataset SHA-256  {reference['dataset_sha256']}",
        f"Split SHA-256    {reference['split_sha256']}",
        f"{len(train):,} training and {len(test):,} test rows. No shared normalized text.",
        *check_models(metrics, train, test, config),
        f"Selected by training CV macro-F1: {metrics['selected_model']}.",
    ]
    check_extensions(clean, set(train.source_id) | set(test.source_id), extensions, config)
    lines.append("Error excerpts and decision score contributions verified against the fitted SVM.")
    lines.append(
        f"{len(extensions)} extension rows checked against their own held-out predictions."
    )
    history = pd.DataFrame(compare(metrics, historical))
    actual = (RESULTS / "milestone_comparison.csv").read_text(encoding="utf-8")
    require(
        actual == history.to_csv(index=False, lineterminator="\n"),
        "Historical comparison CSV differs",
    )
    lines.append("Historical comparison (separate from paper verification) at published precision")
    for group, part in history.groupby("section", sort=False):
        lines.append(f"  {group}   {part['match'].sum()}/{len(part)} match")
    lines.append(
        "See milestone_comparison.csv for each old value, new value and absolute difference."
    )
    check(hashes(stable), reference["artifact_sha256"], "SHA-256")
    lines.append("All deterministic result files and full-precision paper metrics match.")
    if strict:
        lines.append("All archived binary and timing checksums match.")
    else:
        lines.append(
            "Timings, serialized models, figures and run metadata may vary in bytes. "
            "Use --strict-reference for the original archive."
        )
    changes = list(differences(metadata["versions"], reference["versions"], "version"))
    if changes:
        lines.append("Software differences from the paper run")
        lines.extend(changes)
    lines.extend(check_second_study(test, reference["dataset_sha256"]))
    return lines


def check_second_study(test, dataset_hash):
    """Bind the primary post-hoc check and the independent release to the paper."""
    from everyday.experiment import FEEL
    from everyday.verify import verify as verify_comments

    reference, _, selection, _ = read_evidence()
    predictions = csv("predictions.csv").set_index("source_id").loc[test.source_id]
    right = predictions["Linear SVM"].to_numpy() == test.label.to_numpy()
    has_feel = test.text.str.contains(FEEL).to_numpy()
    counts = {
        name: {"n": int(mask.sum()), "correct": int(right[mask].sum())}
        for name, mask in [("feel", has_feel), ("no_feel", ~has_feel)]
    }
    check(counts, reference["primary_slices"], "primary wording analysis")
    check(selection["kaggle_sha256"], dataset_hash, "shared source")
    verify_comments()
    return [
        "Primary wording analysis matched the original test rows and predictions.",
        "Follow-up files, fold ranking, development threshold and both held-out sources verified.",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "text.csv")
    parser.add_argument(
        "--paper", type=Path, help="Also check the title, tables and charts in the submitted DOCX."
    )
    parser.add_argument(
        "--strict-reference", action="store_true", help="Also check original run bytes."
    )
    args = parser.parse_args()
    try:
        frozen = read_json(MANIFEST)
        lines = verify(args.dataset, frozen, args.strict_reference)
        if args.paper:
            from report_generation.check_paper import check_paper

            lines.append(check_paper(args.paper, frozen))
        report = "PASS | Research paper results verified\n" + "\n".join(lines)
        status = 0
    except Exception as error:
        report = f"FAIL | {type(error).__name__}: {error}"
        status = 1
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "verification_report.txt").write_text(report + "\n", encoding="utf-8")
    print(report)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
