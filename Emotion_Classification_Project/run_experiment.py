"""Run one reproducible six-class comparison on the Kaggle Emotions corpus."""

import argparse
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.data_loader import LABELS, load_config, load_source, profile
from src.preprocessing import clean_data
from src.reporting import finish_run, save_models, save_tables
from src.training import evaluate_holdout, make_split, select_model, split_manifest
from src.visualization import generate_figures

ROOT = Path(__file__).resolve().parent


def class_counts(raw, clean, train, test):
    """Summarize the fixed corpus and split after the selection decision."""
    frames = {"original": raw, "retained": clean, "train": train, "test": test}
    return {
        name: frame.label.value_counts().reindex(range(len(LABELS)), fill_value=0).tolist()
        for name, frame in frames.items()
    }


def run(dataset):
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    config = load_config(ROOT)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    raw, fingerprint = load_source(dataset, config)
    clean, audit = clean_data(raw)
    train, test, folds = make_split(clean, config)
    membership = split_manifest(train, test, folds)
    print(f"{config['experiment']} | {len(train):,} train, {len(test):,} test", flush=True)

    for folder in ("results", "saved_models", "figures"):
        (ROOT / folder).mkdir(exist_ok=True)
    (ROOT / "results/verification_report.txt").write_text(
        "Run in progress or awaiting verification. Execute python verify_results.py.\n",
        encoding="utf-8",
    )
    with threadpool_limits(limits=1, user_api="blas"):
        winner, pipelines, validation = select_model(train, folds, config)
        print(f"Selected using training folds: {winner}", flush=True)
        scores, predictions, timings = evaluate_holdout(pipelines, train, test)

    metrics = {
        "models": {name: {**validation[name], **scores[name]} for name in pipelines},
        "selected_model": winner,
        "labels": LABELS,
        "audit": audit,
        "distribution": class_counts(raw, clean, train, test),
    }
    save_models(ROOT, pipelines)
    comparison = save_tables(ROOT, metrics, predictions, timings, membership, profile(raw))
    generate_figures(ROOT)
    finish_run(ROOT, config, fingerprint, metrics, comparison, started)
    print("Run complete. Check results/reproducibility.md and run python verify_results.py.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/text.csv")
    args = parser.parse_args()
    try:
        run(args.dataset)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
