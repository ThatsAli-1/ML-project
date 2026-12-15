"""Check schema, row identity and stratification with exactly divisible class sizes."""

from itertools import islice, product
from pathlib import Path
from string import ascii_lowercase

import numpy as np
import pandas as pd
import pytest

from src.data_loader import LABELS, load_config, load_data
from src.training import make_split

ROOT = Path(__file__).resolve().parents[1]


def test_label_mapping():
    assert list(LABELS) == ["sadness", "joy", "love", "anger", "fear", "surprise"]


def test_source_ids_follow_row_order(tmp_path):
    path = tmp_path / "text.csv"
    path.write_text(",text,label\n999,one,2\n100,two,1\n", encoding="utf-8")
    raw = load_data(path)
    assert raw.source_id.tolist() == [0, 1]
    assert raw.text.tolist() == ["one", "two"]
    assert raw.label.tolist() == [2, 1]


def test_required_columns(tmp_path):
    path = tmp_path / "text.csv"
    path.write_text("text,other\nmessage,0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_data(path)


def test_missing_input_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "text.csv")


def test_leakage_guard_rejects_repeated_text():
    config = dict(load_config(ROOT), sample_size=60, train_size=48)
    contaminated = pd.DataFrame({"text": ["same"] * 72, "label": list(range(6)) * 12})
    with pytest.raises(ValueError, match="leakage"):
        make_split(contaminated, config)


def test_stratified_sample_split_and_training_folds():
    counts = np.array([10000, 5000, 4500, 3000, 2000, 500])
    n = int(counts.sum())
    tokens = islice(product(ascii_lowercase, repeat=4), n)
    clean = pd.DataFrame(
        {
            "source_id": range(n),
            "text": ["word " + "".join(token) for token in tokens],
            "label": np.repeat(np.arange(6), counts),
        }
    )
    config = load_config(ROOT)
    assert config["seed"] == 42
    train, test, folds = make_split(clean, config)
    assert (len(train), len(test), len(folds)) == (16000, 4000, 5)
    assert len(set(train.source_id) | set(test.source_id)) == 20000
    assert set(train.text).isdisjoint(test.text)
    np.testing.assert_array_equal(np.bincount(train.label), counts * 16 // 25)
    np.testing.assert_array_equal(np.bincount(test.label), counts * 4 // 25)

    validation_rows = []
    for fit, valid in folds:
        assert (len(fit), len(valid)) == (12800, 3200)
        assert set(fit).isdisjoint(valid)
        assert set(fit) | set(valid) == set(range(len(train)))
        validation_rows.extend(valid)
        np.testing.assert_array_equal(
            np.bincount(train.iloc[valid].label), np.bincount(train.label) // 5
        )
    assert sorted(validation_rows) == list(range(len(train)))


def test_source_validation_rejects_edited_csv_before_sampling(tmp_path):
    from src.data_loader import load_source

    source = tmp_path / "text.csv"
    source.write_text("text,label\nhello,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_source(source, load_config(ROOT))
