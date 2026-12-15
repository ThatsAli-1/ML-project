"""Optional check of the separately supplied Word paper against the numeric reference."""

import re
from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.table import Table

SECTIONS = (
    "Introduction/Background",
    "Literature Review",
    "Problem Statement and Objectives",
    "Methodology and Proposed Solution",
    "Experiments and Dataset",
    "Final Results and Analysis",
    "Project Outcomes",
    "Reference",
    "Team Roles",
    "Appendix",
    "Proof of Adherence to Ethics and Integrity",
)
ROSTER = [
    ("Ali Ahmed Albahrani", "223010869", "Data and preprocessing"),
    ("Muhanad Alsalem", "223012114", "Evaluation and report"),
    ("Moaml Aldhneen", "223045372", "Modeling"),
]


def check_template(document, frozen):
    """Verify the course outline, location of tables and supporting evidence."""
    expected = [f"{i}. {title}" for i, title in enumerate(SECTIONS, 1)]
    headings = [p.text for p in document.paragraphs if p.style.name == "Heading 1"]
    if headings != expected:
        raise ValueError("The 11 course sections must appear in template order.")

    section = 0
    content = [[] for _ in range(12)]
    table_sections = []
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            table_sections.append(section)
        elif item.style.name == "Heading 1":
            section += 1
        elif item.text.strip():
            content[section].append(item)
    if table_sections != [0, 5, 5, *([6] * 7), 9, 10, 10]:
        raise ValueError("Unexpected placement of course tables.")
    text = [" ".join(p.text for p in group) for group in content]
    for i in (1, 2, 3, 4, 5, 6):
        if not any(p.style.name == "Normal" for p in content[i]):
            raise ValueError(f"Missing text under {expected[i - 1]}")
    if any(
        term not in text[0]
        for term in (
            "King Faisal University",
            "Machine Learning (CS-415)",
            "Department of Computer Science-CCSIT",
            "Prof. Alaa Sagheer",
        )
    ):
        raise ValueError("Incomplete course cover.")

    def cells(index):
        return [
            [cell.text.strip() for cell in row.cells]
            for row in document.tables[index].rows
        ]

    if cells(0)[1:] != [[name, sid] for name, sid, _ in ROSTER]:
        raise ValueError("Incorrect names or student IDs on the cover.")
    outcomes = [p for p in content[7] if p.style.name == "List Bullet"]
    if len(outcomes) != 4:
        raise ValueError("Expected four listed project outcomes.")
    refs = re.findall(r"\[(\d+)\]", text[8])
    cited = set(re.findall(r"\[(\d+)(?:\]|,)", " ".join(text[1:8])))
    if refs != [str(i) for i in range(1, 14)] or set(refs) != cited:
        raise ValueError("Numbered references and in-text citations disagree.")
    roles = cells(10)
    if len(roles) != 4 or roles[0] != ["Group Member", "Role"]:
        raise ValueError("Missing team roles table.")
    for row, (name, _, role) in zip(roles[1:], ROSTER):
        if row[0] != name or not row[1].startswith(role + ". "):
            raise ValueError(f"Incorrect team role for {name}.")

    url = (
        "https://colab.research.google.com/github/ThatsAli-1/ML-project/blob/main/"
        "Emotion_Classification_Project/notebooks/Emotion_Classification.ipynb"
    )
    if url not in [link.url for p in content[10] for link in p.hyperlinks]:
        raise ValueError("Missing direct Colab link in the appendix.")
    tag = "-".join(name.replace(" ", "_") for name, _, _ in ROSTER)
    if f"Source_Code_{tag}.zip" not in text[10]:
        raise ValueError("Missing source archive location.")
    locations = [path for row in cells(11)[1:] for path in row[0].split(", ")]
    root = Path(__file__).resolve().parents[1]
    expected_paths = {
        "run_experiment.py",
        "config.yaml",
        "src/",
        "predict.py",
        "saved_models/",
        "verify_results.py",
        "tests/",
        "notebooks/",
        "results/",
        "figures/",
        "report_generation/",
        "data/README.md",
    }
    if set(locations) != expected_paths or not all(
        (root / path).exists() for path in expected_paths
    ):
        raise ValueError("Appendix source locations disagree with the package.")
    labels = frozen["metrics"]["labels"]
    samples = [
        [str(q["source_id"]), q["excerpt"], str(labels.index(q["actual"])), q["actual"]]
        for q in frozen["qualitative"]
    ]
    if cells(12)[1:] != samples:
        raise ValueError("Appendix dataset samples differ from the recorded excerpts.")
    for term in (
        "Attribution",
        "plagiarism prevention",
        "Responsible data use",
        "ChatGPT",
        "Codex",
        "verification",
    ):
        if term not in text[11]:
            raise ValueError(f"Missing integrity disclosure: {term}")


def check_paper(path, frozen):
    """Read actual text in tables I–IX and compare embedded charts to the original PNGs."""
    document = Document(path)
    check_template(document, frozen)
    title = "Emotion Classification in Social Media Text Using Machine Learning: A Comparative and Reproducible Study"
    authors = [row[0] for row in ROSTER]
    title += " by " + ", ".join(authors[:-1]) + " and " + authors[-1]
    printed = next(p.text for p in document.paragraphs if p.style.name == "Title")
    if " ".join(printed.split()) != title or document.core_properties.title != title:
        raise ValueError("Incorrect cover or document title")
    tables = [
        [[cell.text.strip() for cell in row.cells] for row in t.rows[1:]]
        for t in document.tables
    ]
    metrics = frozen["metrics"]
    models = metrics["models"]
    history = frozen["historical"]
    checks = 0

    def match(table, row, expected, first_col=0):
        nonlocal checks
        actual = tables[table][row]
        for j, value in enumerate(expected, first_col):
            if actual[j] != str(value):
                raise ValueError(
                    f"Word table {table}, data row {row + 1}, column {j + 1}: "
                    f"expected {value!r}, found {actual[j]!r}"
                )
            checks += 1

    def four(values):
        return [format(x, ".4f") for x in values]

    for i, (key, n) in enumerate(metrics["audit"].items()):
        match(1, i, [f"{history['audit'][key]:,}", f"{n:,}"], 1)
    d = metrics["distribution"]
    model = models[metrics["selected_model"]]
    for i, label in enumerate(metrics["labels"]):
        tr, te = d["train"][i], d["test"][i]
        match(
            2,
            i,
            [
                i,
                label.title(),
                f"{d['retained'][i]:,}",
                f"{tr + te:,}",
                f"{tr:,}",
                f"{te:,}",
            ],
        )
        counts = model["confusion_matrix"]
        extra = sum(row[i] for row in counts) - counts[i][i]
        values = model["per_class"][label]
        match(
            6,
            i,
            [
                label.title(),
                f"{te:,}",
                te - counts[i][i],
                extra,
                *four(values[m] for m in ("precision", "recall", "f1")),
            ],
        )
    totals = [sum(d[x]) for x in ("retained", "train", "test")]
    match(
        2,
        6,
        [
            "",
            "Total",
            f"{totals[0]:,}",
            f"{sum(totals[1:]):,}",
            f"{totals[1]:,}",
            f"{totals[2]:,}",
        ],
    )
    index = {
        "Majority baseline": "Majority",
        "Logistic Regression": "Logistic",
        "Random Forest": "Forest",
        "Linear SVM": "Linear SVM",
    }
    for name, data in models.items():
        alias = index[name]
        for table in (3, 4, 5, 7):
            i = [row[0] for row in tables[table]].index(alias)
            if table == 3:
                match(table, i, [alias, *four(data["cv_scores"])])
            if table == 4:
                acc = Decimal(str(data["accuracy"])) * 100
                printed = acc.quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
                match(
                    table,
                    i,
                    [
                        alias,
                        f"{int(acc * totals[2] / 100):,}",
                        f"{printed}%",
                        *four(
                            data[k]
                            for k in ("macro_precision", "macro_recall", "macro_f1")
                        ),
                    ],
                )
            if table == 5:
                times = next(r for r in frozen["timings"] if r["model"] == name)
                match(
                    table,
                    i,
                    [
                        alias,
                        *four(
                            data[k]
                            for k in (
                                "weighted_precision",
                                "weighted_recall",
                                "weighted_f1",
                            )
                        ),
                        f"{times['fit_seconds']:.3f}",
                        f"{times['predict_seconds']:.3f}",
                    ],
                )
            if table == 7:
                past = history["models"][name]
                gap = abs(acc - Decimal(str(past["accuracy_pct"])))
                before, after = past["cv_mean"], data["cv_mean"]
                match(
                    table,
                    i,
                    [
                        alias,
                        *four([before, after]),
                        f"{abs(after - before):.5f}",
                        f"{past['accuracy_pct']:.2f}",
                        f"{acc:.3f}",
                        f"{gap:.3f}",
                    ],
                )
    for i, r in enumerate(frozen["qualitative"]):
        match(
            8,
            i,
            [
                r["source_id"],
                r["excerpt"],
                r["actual"],
                r["predicted"],
                f"{r['margin']:.3f}",
            ],
        )
    wording = frozen["wording"]
    all_cases = {"n": totals[2], "correct": sum(row[i] for i, row in enumerate(counts))}
    for key in ("n", "correct"):
        if sum(group[key] for group in wording.values()) != all_cases[key]:
            raise ValueError(
                "Wording totals disagree with the held-out confusion counts."
            )
    for i, (name, group) in enumerate(
        [
            ("Present", wording["present"]),
            ("Absent", wording["absent"]),
            ("All messages", all_cases),
        ]
    ):
        n, hits = group["n"], group["correct"]
        printed = (Decimal(100 * hits) / n).quantize(
            Decimal(".01"), rounding=ROUND_HALF_UP
        )
        match(9, i, [name, f"{n:,}", f"{hits:,}", f"{n - hits:,}", f"{printed}%"])
    with ZipFile(path) as archive:
        digests = {
            sha256(archive.read(n)).hexdigest()
            for n in archive.namelist()
            if n.startswith("word/media/")
        }
    figures = [
        "class_retention",
        "workflow",
        "cv_performance",
        "macro_scores",
        "confusion_all",
        "per_class",
        "milestone_comparison",
    ]
    for fig in figures:
        if frozen["reference_only_sha256"][f"figures/{fig}.png"] not in digests:
            raise ValueError(f"Paper figure missing or changed: {fig}")
    return (
        f"Word title and tables I–IX checked ({checks} entries). All {len(figures)} figure images match.\n"
        "Checked all 11 template headings, roster, outcomes, citations, roles, "
        "appendix paths, four dataset excerpts and integrity disclosures."
    )
