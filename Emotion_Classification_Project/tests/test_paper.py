"""Check the integrated report generator offline, including a deliberately changed result."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from docx import Document

from report_generation.check_paper import check_paper

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "report_generation"


@pytest.fixture(scope="module")
def paper(tmp_path_factory):
    target = tmp_path_factory.mktemp("report")
    subprocess.run(
        [sys.executable, str(PAPER / "build_paper.py"), "--output-dir", str(target)], check=True
    )
    return target / "Final_Research_Paper.docx", json.loads(
        (PAPER / "submission_manifest.json").read_text(encoding="utf-8")
    )


def test_paper_matches_both_experiments(paper):
    path, manifest = paper
    assert "Social Media Text" in Document(path).core_properties.title
    assert "I–XIV" in check_paper(path, manifest)


@pytest.mark.parametrize("number", [4, 12, 14])
def test_reject_changed_result(paper, tmp_path, number):
    path, manifest = paper
    copy = Document(path)
    copy.tables[number].cell(1, 2).text = "0"
    changed = tmp_path / "changed.docx"
    copy.save(changed)
    with pytest.raises(ValueError, match=f"Word table {number},"):
        check_paper(changed, manifest)
