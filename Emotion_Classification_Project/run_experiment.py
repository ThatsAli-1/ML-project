"""Reproduce the fixed primary experiment and the separate sensitivity analysis."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import random

import numpy as np
from threadpoolctl import threadpool_limits

from src.data_loader import LABELS, load_config, load_data, profile, sha256
from src.extensions import run_extensions
from src.preprocessing import clean_data
from src.reporting import finish_run, save_tables
from src.training import make_split, run_primary, split_manifest
from src.visualization import generate_figures

ROOT = Path(__file__).resolve().parent


def run(dataset):
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    config = load_config(ROOT)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    if not dataset.is_file():
        raise FileNotFoundError("Missing text.csv. See data/README.md for download instructions.")
    fingerprint = sha256(dataset)
    if fingerprint != config["dataset_sha256"]:
        raise ValueError(
            f"Expected Kaggle v1 SHA-256 {config['dataset_sha256']}, found {fingerprint}. "
            "Use the unedited file from the archive."
        )
    raw = load_data(dataset)
    if len(raw) != config["expected_records"]:
        raise ValueError(f"Unexpected row count: {len(raw)}")
    data_profile = profile(raw)
    clean, audit = clean_data(raw)
    print(config["experiment"], audit, flush=True)
    train, test, folds = make_split(clean, config)
    membership = split_manifest(train, test, folds)
    distribution = {}
    for name, frame in zip(("original", "retained", "train", "test"), (raw, clean, train, test)):
        distribution[name] = (
            frame.label.value_counts().reindex(range(len(LABELS)), fill_value=0).tolist()
        )
    for folder in ("results", "saved_models", "figures"):
        (ROOT / folder).mkdir(exist_ok=True)
    # Never carry a previous run's success message across an interrupted execution.
    (ROOT / "results/verification_report.txt").write_text(
        "New run. Execute python verify_results.py to verify it.\n", encoding="utf-8"
    )
    with threadpool_limits(limits=1, user_api="blas"):
        results, winner, predictions, timings = run_primary(train, test, folds, config, ROOT)
        metrics = dict(
            models=results,
            selected_model=winner,
            labels=LABELS,
            audit=audit,
            distribution=distribution,
        )
        comparison = save_tables(ROOT, metrics, predictions, timings, membership, data_profile)
        print("Running separate, disjoint Linear SVM sensitivity experiments.", flush=True)
        run_extensions(clean, train, test, config, ROOT)
    generate_figures(ROOT)
    finish_run(ROOT, config, fingerprint, metrics, comparison, started)
    print("Run complete. See results/reproducibility.md and run python verify_results.py.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/text.csv")
    args = parser.parse_args()
    try:
        run(args.dataset)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
