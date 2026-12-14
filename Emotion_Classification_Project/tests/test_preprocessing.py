"""Check the order of row exclusions as well as normalization itself."""

import pandas as pd
import pytest

from src.preprocessing import clean_data, normalize


@pytest.mark.parametrize(
    "message, expected",
    [
        ("read https://a.example/page?q=happy now", "read now"),
        ("HELLO @team_lead42 THERE", "hello there"),
        ("a #HappyDay and #More", "a happyday and more"),
        (" \tNo, I am NOT feeling better.\n", "no i am not feeling better"),
        ("they're running... 23-miles!", "they re running miles"),
        ("  123  #!!! @abc 😄  ", ""),
    ],
)
def test_normalization(message, expected):
    assert normalize(message) == expected
    assert normalize(expected) == expected


def test_reject_empty_and_missing_text():
    raw = pd.DataFrame(
        {
            "source_id": range(4),
            "text": [None, "    ", "@only 4!", "keep me"],
            "label": [1, 2, 3, 0],
        }
    )
    clean, audit = clean_data(raw)
    assert audit["empty_texts"] == 3
    assert clean.source_id.tolist() == [3]


@pytest.mark.parametrize("invalid", [-1, 6, 1.5, "unknown", None])
def test_reject_invalid_before_conflict_detection(invalid):
    raw = pd.DataFrame(
        {
            "source_id": [2, 7],
            "text": ["Same!", "same"],
            "label": [invalid, 1],
        }
    )
    clean, audit = clean_data(raw)
    assert audit["invalid_labels"] == 1
    assert audit["conflicting_groups"] == 0
    assert clean.source_id.tolist() == [7]


def test_conflicts_removed_in_full_then_first_copy_retained():
    # "glad" has two votes for the same label and one dissenting vote.
    # The first "okay" has a larger ID than the second, but still wins.
    raw = pd.DataFrame(
        {
            "source_id": [9, 8, 7, 6, 5, 4, 3],
            "text": ["Glad", "#Okay", "glad!", "glad", "okay", "Huh?", "huh"],
            "label": [1, 0, 1, 2, 0, 5, 4],
        }
    )
    clean, audit = clean_data(raw)
    assert audit == {
        "original_records": 7,
        "invalid_labels": 0,
        "empty_texts": 0,
        "conflicting_groups": 2,
        "conflicting_records": 5,
        "duplicate_records": 1,
        "retained_records": 1,
    }
    assert clean.source_id.tolist() == [8]
    assert clean.text.tolist() == ["okay"]
