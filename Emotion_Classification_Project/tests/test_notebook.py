"""Check the professor-facing notebook and portable data without a download."""

import hashlib
import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/Emotion_Classification.ipynb"
REPLAY = NOTEBOOK.with_name("replay.npz")


def test_notebook_has_results_in_every_cell():
    book = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(book)
    cells = [c for c in book.cells if c.cell_type == "code"]
    assert [c.execution_count for c in cells] == list(range(1, 17))
    assert all(c.outputs for c in cells)
    assert not any(o.output_type == "error" for c in cells for o in c.outputs)
    assert sum("image/png" in o.get("data", {}) for c in cells for o in c.outputs) == 2
    digest = hashlib.sha256(REPLAY.read_bytes()).hexdigest()
    assert digest in "\n".join(c.source for c in cells)
    assert "All 4,000 live SVM predictions match" in cells[-1].outputs[-1].text
    assert "0 of 3,200 predictions differ" in cells[-1].outputs[-1].text


def test_replay_matches_project_files_and_folds():
    data = ROOT / "results"
    split = pd.read_csv(data / "split_manifest.csv")
    expected = pd.read_csv(data / "predictions.csv")
    with np.load(REPLAY, allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())
        assert meta["metrics"] == json.loads(
            (data / "metrics.json").read_text(encoding="utf-8")
        )
        for key in ("source_id", "fold", "label"):
            np.testing.assert_array_equal(z[key], split[key])
        names = meta["names"]
        np.testing.assert_array_equal(z["test_predictions"], expected[names])
        train = split.loc[split.split == "train"]
        preds = z["oof"]
        assert preds.shape == (len(train), len(names))
        for j, name in enumerate(names):
            for k, group in train.groupby("fold"):
                score = f1_score(group.label, preds[group.index, j], average="macro")
                archived = meta["metrics"]["models"][name]["cv_scores"][k - 1]
                np.testing.assert_allclose(score, archived, rtol=0, atol=1e-15)
