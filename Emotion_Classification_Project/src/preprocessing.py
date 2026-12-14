"""Deterministic cleaning. Corpus exclusions precede random sampling."""

import re

import numpy as np
import pandas as pd

from .data_loader import LABELS

URL = re.compile(r"(?:https?://|www\.)\S+")
MENTION = re.compile(r"@\w+")
NON_LETTERS = re.compile("[^a-z]+")


def normalize(text):
    """Keep English letters, including hashtag words, negations and stopwords."""
    if not isinstance(text, str):
        return ""
    text = URL.sub(" ", text.lower())
    text = MENTION.sub(" ", text)
    return NON_LETTERS.sub(" ", text.replace("#", " ")).strip()


def clean_data(raw):
    """Remove all rows of multi-label groups, then keep each first occurrence."""
    ids = raw["source_id"] if "source_id" in raw else np.arange(len(raw))
    frame = pd.DataFrame(
        {
            "source_id": ids,
            "text": raw["text"].map(normalize),
            "label": pd.to_numeric(raw["label"], errors="coerce"),
        }
    )
    valid = frame["label"].isin(range(len(LABELS)))
    empty = frame["text"].eq("") & valid
    frame = frame.loc[valid & ~empty].copy()
    frame["label"] = frame["label"].astype(int)
    distinct = frame.groupby("text", sort=False)["label"].nunique()
    conflicts = distinct.index[distinct > 1]
    ambiguous = frame["text"].isin(conflicts)
    unambiguous = frame.loc[~ambiguous]
    clean = unambiguous.drop_duplicates("text", keep="first").reset_index(drop=True)
    audit = {
        "original_records": len(raw),
        "invalid_labels": int((~valid).sum()),
        "empty_texts": int(empty.sum()),
        "conflicting_groups": len(conflicts),
        "conflicting_records": int(ambiguous.sum()),
        "duplicate_records": len(unambiguous) - len(clean),
        "retained_records": len(clean),
    }
    return clean, audit
