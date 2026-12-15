"""Check the report generator offline, including a deliberately changed result."""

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
        [sys.executable, str(PAPER / "build_paper.py"), "--output-dir", str(target)],
        check=True,
    )
    return target / "Final_Research_Paper.docx", json.loads(
        (PAPER / "submission_manifest.json").read_text(encoding="utf-8")
    )


def test_paper_matches_one_held_out_comparison(paper):
    path, manifest = paper
    doc = Document(path)
    byline = "by Ali Ahmed Albahrani, Muhanad Alsalem and Moaml Aldhneen"
    assert "Social Media Text" in doc.core_properties.title
    assert doc.core_properties.title.endswith(byline)
    assert next(p.text for p in doc.paragraphs if p.style.name == "Title").endswith(
        byline
    )
    assert "I–IX" in check_paper(path, manifest)


@pytest.mark.parametrize("number", [4, 8, 9])
def test_reject_changed_result(paper, tmp_path, number):
    path, manifest = paper
    copy = Document(path)
    copy.tables[number].cell(1, 2).text = "0"
    changed = tmp_path / "changed.docx"
    copy.save(changed)
    with pytest.raises(ValueError, match=f"Word table {number},"):
        check_paper(changed, manifest)


@pytest.mark.parametrize(
    "change, error",
    [
        ("order", "template order"),
        ("roster", "student IDs"),
        ("outcomes", "project outcomes"),
        ("reference", "citations disagree"),
        ("role", "team role"),
        ("path", "source locations"),
        ("sample", "dataset samples"),
        ("disclosure", "integrity disclosure"),
    ],
)
def test_reject_template_omissions(paper, tmp_path, change, error):
    path, manifest = paper
    copy = Document(path)
    if change == "order":
        next(
            p for p in copy.paragraphs if p.text.startswith("7. Project")
        ).text = "7. Extra"
    elif change == "roster":
        copy.tables[0].cell(1, 1).text = ""
    elif change == "outcomes":
        next(
            p for p in copy.paragraphs if p.style.name == "List Bullet"
        ).style = "Normal"
    elif change == "reference":
        next(p for p in copy.paragraphs if p.style.name == "Reference").clear()
    elif change == "role":
        copy.tables[10].cell(2, 1).text = ""
    elif change == "path":
        copy.tables[11].cell(1, 0).text = "missing.py"
    elif change == "sample":
        copy.tables[12].cell(1, 1).text = "unknown"
    elif change == "disclosure":
        next(p for p in copy.paragraphs if "ChatGPT" in p.text).clear()
    changed = tmp_path / "changed.docx"
    copy.save(changed)
    with pytest.raises(ValueError, match=error):
        check_paper(changed, manifest)
