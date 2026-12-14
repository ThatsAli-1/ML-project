"""Offline tests for the comment extension. No test step downloads a model."""

import hashlib
import shutil

import numpy as np
import pandas as pd
import pytest

from .corpus import assert_disjoint, go_rows, surface
from .encoder import fetch_checked
from .learning import (
    RECIPES,
    blocks,
    choices,
    combine,
    gate_stats,
    select_gate,
    select_recipe,
    vectorizers,
)
from .predictor import RELEASE, Predictor
from .verify import verify


def test_surface():
    assert surface("[NAME] I'm #amazed! @bot https://a.com") == "i'm #amazed!"


def test_holdout_requires_distinct_text():
    frame = pd.DataFrame({"key": ["a message", "another"]})
    assert_disjoint(frame, pd.DataFrame({"key": ["new"]}))
    with pytest.raises(ValueError, match="overlapping"):
        assert_disjoint(frame, frame)


def test_label_mapping_filter_and_prior_split_precedence(tmp_path, monkeypatch):
    (tmp_path / "emotions.txt").write_text(
        "neutral\nanger\nlove\nsurprise\nfear\njoy\nsadness\nanger_extra\n"
    )
    (tmp_path / "train.tsv").write_text(
        "Hi!\t0\ta\nHi.\t0\tb\nwhat\t3\tc\n[NAME] What?\t1\td\n"
        "Other\t7\te\nTwo\t1,2\tf\nReserved\t1\tg\nSweet\t2\th\n"
    )
    monkeypatch.setattr("everyday.corpus.fetch_checked", lambda path, *_: path)
    rows = go_rows(tmp_path, "train", {"reserved"})
    assert list(rows.key) == ["hi", "sweet"] and list(rows.label) == [6, 2]


def test_validation_only_tokens_absent():
    fitted = vectorizers(["quiet clear", "quiet clear", "quiet clear"])
    matrices = blocks(fitted, ["zzyyxx"], np.ones((1, 384)))
    assert matrices[0].nnz == matrices[1].nnz == 0
    assert combine(matrices, RECIPES[-1]).nnz == 384


def test_neutral_rival_tie_and_clear_lead():
    scores = np.array([[0, 0, 2, 0, 0, 0, 3], [2, 2, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0]])
    labels, lead = choices(scores)
    assert labels.tolist() == [2, 0, 4] and lead.tolist() == [-1, 0, 2]


def test_gate_counts_incorrect_emotion_and_neutral_answers():
    y = np.array([0, 1, 2, 6, 6])
    predicted = np.array([0, 2, 2, 0, 0])
    stats = gate_stats(y, predicted, np.array([0.8, 0.8, 0.1, 0.5, -1]), 0.1)
    assert stats["precision"] == stats["recall"] == 1 / 3
    assert stats["emotion_coverage"] == 2 / 3 and stats["neutral_rejection"] == 0.5


def test_minimum_coverage_and_threshold():
    scores = np.zeros((3, 7))
    scores[0, 0] = 0.8
    scores[1, 1] = 0.5
    scores[2, 1] = 0.1
    value, curve = select_gate(np.array([0, 1, 6]), scores)
    assert value == 0.1 and len(curve) == 21
    with pytest.raises(ValueError, match="coverage"):
        select_gate(np.array([0, 1, 6]), np.zeros((3, 7)))


def test_cv_selection_uses_mean_only():
    table = pd.DataFrame(
        {
            "recipe": ["words", "words", "words_chars", "words_chars"],
            "objective": [0.9, 0.2, 0.6, 0.6],
        }
    )
    assert select_recipe(table).name == "words_chars"


def test_pinned_assets_cannot_change(tmp_path):
    file = tmp_path / "model"
    file.write_bytes(b"test")
    sha = hashlib.sha256(b"test").hexdigest()
    assert fetch_checked(file, "unused", sha) == file
    with pytest.raises(ValueError, match="checksum"):
        fetch_checked(file, "unused", "a" * 64)


def test_reference_results():
    verify()


def test_verification_rejects_edited_rows(tmp_path):
    shutil.copytree(RELEASE, tmp_path / "model")
    file = tmp_path / "model" / "predictions.csv"
    file.write_bytes(file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="predictions"):
        verify(tmp_path / "model")


def test_classifier_corruption_detected_before_loading(tmp_path):
    shutil.copy(RELEASE / "selection.json", tmp_path)
    (tmp_path / "classifier.joblib").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        Predictor(tmp_path)


def test_optional_forced_mode_preserves_winner_and_threshold():
    probe = Predictor.__new__(Predictor)
    probe.bundle = {"threshold": 0.4}
    probe.rank = lambda _: (2, 0.3)
    assert probe.predict("example") is None
    assert probe.predict("example", force_six=True) == "love"
    probe.rank = lambda _: (2, 0.5)
    assert probe.predict("example") == "love"


def test_blank_message_rejected_before_feature_extraction():
    probe = Predictor.__new__(Predictor)
    with pytest.raises(ValueError, match="English"):
        probe.predict("123 https://example.com")


def test_published_cli_uses_local_data_and_can_compare(monkeypatch, capsys, tmp_path):
    from predict import load_selected, predict_emotion

    from .__main__ import main

    message = "The library opens at noon."
    model = Predictor(assets=tmp_path)
    assert not list(tmp_path.iterdir())
    expected = model.predict(message) or "uncertain"
    prior = predict_emotion(load_selected(), message)
    monkeypatch.setattr(
        "sys.argv", ["everyday", "--compare", "--interactive", "--assets", str(tmp_path)]
    )
    lines = iter(["", message, ":quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    main()
    output = capsys.readouterr().out
    assert f"Everyday: {expected}" in output and f"Paper SVM: {prior}" in output
    assert "%" not in output


def test_published_forced_mode():
    model = Predictor()
    assert model.predict("A calendar and a table", force_six=True) in model.bundle["labels"][:6]
