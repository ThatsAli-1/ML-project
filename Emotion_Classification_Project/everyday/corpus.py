"""Make fixed Kaggle and GoEmotions partitions with disjoint normalized text."""

import csv
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import LABELS, load_config, load_data, sha256
from src.preprocessing import clean_data, normalize

from .encoder import BASE, fetch_checked

PROJECT = BASE.parent
GO_REV = "7951440944924ac61b6e2f9a2a3c715834005c40"
GO_URL = (
    f"https://raw.githubusercontent.com/google-research/google-research/{GO_REV}/goemotions/data/"
)
CHECKSUMS = {
    "emotions.txt": "45c3ef86782d2a4d7fedcd6d8c111aa0d0e94720689bd164fac94fefb4495a89",
    "train.tsv": "1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5",
    "dev.tsv": "575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62",
    "test.tsv": "0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4",
}
TARGETS = LABELS + ["neutral"]


def surface(text):
    """Keep contractions and punctuation. Remove masked identifiers and links."""
    text = re.sub(r"\[(?:NAME|RELIGION|URL)\]", " ", text)
    text = re.sub(r"(?:https?://|www\.)\S+|@\w+", " ", text.lower())
    return " ".join(text.split())


def go_rows(folder, split, seen):
    def get(name):
        return fetch_checked(folder / name, GO_URL + name, CHECKSUMS[name])

    names = get("emotions.txt").read_text(encoding="utf-8").splitlines()
    frame = pd.read_csv(
        get(split + ".tsv"),
        sep="\t",
        names=["raw", "tag", "id"],
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype=str,
    )
    # Match single labels by name. Do not force the other 21 categories into six.
    mapping = {str(names.index(name)): i for i, name in enumerate(TARGETS)}
    frame = frame[frame.tag.isin(mapping)].copy()
    frame["label"] = frame.tag.map(mapping)
    frame["text"] = frame.raw.map(surface)
    frame["key"] = frame.text.map(normalize)
    frame = frame[frame.key.ne("") & ~frame.key.isin(seen)]
    if split == "train":
        frame = frame[frame.groupby("key").label.transform("nunique").eq(1)]
    frame = frame.drop_duplicates("key").reset_index(drop=True)
    return frame[["id", "text", "key", "label"]].assign(source="GoEmotions")


def kaggle(data):
    if sha256(data) != load_config(PROJECT)["dataset_sha256"]:
        raise ValueError("Use the original v1 data/text.csv as documented in data/README.md.")
    cleaned, _ = clean_data(load_data(data))
    primary = pd.read_csv(PROJECT / "results/split_manifest.csv")
    earlier = pd.read_csv(PROJECT / "results/extensions_manifest.csv")
    train = (
        cleaned.set_index("source_id")
        .loc[primary.loc[primary.split == "train", "source_id"]]
        .reset_index()
    )
    if len(train) != 16000:
        raise ValueError("Restore the original training manifest.")
    excluded = set(primary.source_id) | set(earlier.source_id)
    pool = cleaned[~cleaned.source_id.isin(excluded)]
    test, _ = train_test_split(pool, train_size=4000, stratify=pool.label, random_state=415)

    def prepare(frame):
        return (
            frame.rename(columns={"source_id": "id"})
            .assign(source="Kaggle", key=frame.text)
            .reset_index(drop=True)
        )

    return prepare(train), prepare(test), set(cleaned.text)


def development(data, folder):
    train, holdout, reserved = kaggle(data)
    # Keep every cleaned Kaggle text out of GoEmotions, including prior study rows.
    extra = go_rows(folder, "train", reserved)
    dev = go_rows(folder, "dev", reserved | set(extra.key))
    fit = pd.concat([train, extra], ignore_index=True)
    return fit, dev, holdout, reserved


def assert_disjoint(*frames):
    seen = set()
    for frame in frames:
        keys = set(frame.key)
        if "" in keys or len(keys) != len(frame) or seen & keys:
            raise ValueError("Empty, repeated or overlapping normalized text.")
        seen.update(keys)
