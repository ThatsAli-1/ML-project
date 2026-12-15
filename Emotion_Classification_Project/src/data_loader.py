"""Load the public CSV and preserve original row positions as identifiers."""

from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def sha256(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def load_config(root):
    return yaml.safe_load((Path(root) / "config.yaml").read_text(encoding="utf-8"))


def load_data(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}. See data/README.md for Kaggle setup.")
    # Preserve words such as 'null'. Only an empty field counts as missing.
    data = pd.read_csv(path, keep_default_na=False, na_values=[""])
    missing = {"text", "label"} - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    data["source_id"] = np.arange(len(data))
    return data


def profile(raw):
    """Describe the input before any exclusions. Never use identifiers as features."""
    text = raw["text"].fillna("").astype(str)
    return {
        "dtypes": {k: str(v) for k, v in raw.dtypes.items() if k != "source_id"},
        "missing": {k: int(raw[k].isna().sum()) for k in raw if k != "source_id"},
        "ignored_columns": [k for k in raw if k not in ("source_id", "label", "text")],
        "unique_raw_texts": int(text.nunique()),
        "repeated_raw_texts_beyond_first": int(text.duplicated().sum()),
        "repeated_text_label_pairs_beyond_first": int(raw.duplicated(["text", "label"]).sum()),
        "raw_conflicting_groups": int((raw.groupby("text")["label"].nunique() > 1).sum()),
        "outside_lowercase_ascii_and_space": int(text.str.contains("[^a-z ]").sum()),
        "exported_index_matches_position": (
            bool(raw["Unnamed: 0"].equals(raw["source_id"])) if "Unnamed: 0" in raw else None
        ),
    }


def load_source(path, config):
    """Check the pinned source before any sampling or fitting takes place."""
    if not Path(path).is_file():
        raise FileNotFoundError("Missing text.csv. See data/README.md for download instructions.")
    fingerprint = sha256(path)
    if fingerprint != config["dataset_sha256"]:
        raise ValueError(
            f"Expected Kaggle v1 SHA-256 {config['dataset_sha256']}, found {fingerprint}. "
            "Use the unedited file from the archive."
        )
    raw = load_data(path)
    if len(raw) != config["expected_records"]:
        raise ValueError(f"Unexpected row count: {len(raw)}")
    return raw, fingerprint
