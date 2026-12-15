"""One-time author tool for a new submission, never invoked by the experiment or verifier."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_data
from src.preprocessing import normalize
from verify_results import (
    MANIFEST,
    PAPER,
    RESULTS,
    STABLE,
    csv,
    hashes,
    read_json,
    verify,
    wording_counts,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "text.csv")
    args = parser.parse_args()
    if MANIFEST.exists():
        raise SystemExit("Reference already exists. No file changed.")
    metadata = read_json(RESULTS / "run_metadata.json")
    files = [
        "results/" + name for name in ("run_metadata.json", "timings.csv", "reproducibility.md")
    ]
    for pattern in ("figures/*.png", "figures/*.pdf", "saved_models/*.joblib"):
        files.extend(path.relative_to(ROOT).as_posix() for path in sorted(ROOT.glob(pattern)))
    ids = csv("predictions.csv").source_id
    held = load_data(args.dataset).set_index("source_id").loc[ids].reset_index()
    held["text"] = held.text.map(normalize)
    metrics = read_json(RESULTS / "metrics.json")
    snapshot = {
        "split_ids": {
            name: group.source_id.tolist()
            for name, group in csv("split_manifest.csv").groupby("split")
        },
        "profile": read_json(RESULTS / "data_profile.json"),
        "hardware": metadata["hardware"],
        "qualitative": read_json(PAPER / "qualitative.json"),
        "metrics": metrics,
        "historical": read_json(PAPER / "milestone.json"),
        "wording": wording_counts(held, metrics["selected_model"]),
        "timings": csv("timings.csv").to_dict("records"),
        "config": metadata["config"],
        "versions": metadata["versions"],
        "dataset_sha256": metadata["dataset_sha256"],
        # Binds each ordered source ID, label, fold, partition and normalized text digest.
        "split_sha256": metadata["split_sha256"],
        "artifact_sha256": hashes("results/" + name for name in STABLE),
        "reference_only_sha256": hashes(files),
    }
    verify(args.dataset, snapshot, strict=True)
    payload = json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False)
    with MANIFEST.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload + "\n")
    print("Created report_generation/submission_manifest.json after independent checks.")


if __name__ == "__main__":
    main()
