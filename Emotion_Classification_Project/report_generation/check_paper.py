"""Optional check of the separately supplied Word paper against the numeric reference."""

from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from zipfile import ZipFile

from docx import Document


def check_paper(path, frozen):
    """Read actual text in tables I–IX and compare embedded charts to the original PNGs."""
    document = Document(path)
    if len(document.tables) != 10:
        raise ValueError("Expected the team roster and nine numbered tables.")
    title = "Emotion Classification in Social Media Text Using Machine Learning: A Comparative and Reproducible Study"
    printed = next(p.text for p in document.paragraphs if p.style.name == "Title")
    if " ".join(printed.split()) != title or document.core_properties.title != title:
        raise ValueError("Incorrect cover or document title")
    tables = [
        [[cell.text.strip() for cell in row.cells] for row in t.rows[1:]] for t in document.tables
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
            2, i, [i, label.title(), f"{d['retained'][i]:,}", f"{tr + te:,}", f"{tr:,}", f"{te:,}"]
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
        ["", "Total", f"{totals[0]:,}", f"{sum(totals[1:]):,}", f"{totals[1]:,}", f"{totals[2]:,}"],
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
                        *four(data[k] for k in ("macro_precision", "macro_recall", "macro_f1")),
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
                            for k in ("weighted_precision", "weighted_recall", "weighted_f1")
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
            8, i, [r["source_id"], r["excerpt"], r["actual"], r["predicted"], f"{r['margin']:.3f}"]
        )
    wording = frozen["wording"]
    all_cases = {"n": totals[2], "correct": sum(row[i] for i, row in enumerate(counts))}
    for key in ("n", "correct"):
        if sum(group[key] for group in wording.values()) != all_cases[key]:
            raise ValueError("Wording totals disagree with the held-out confusion counts.")
    for i, (name, group) in enumerate(
        [
            ("Present", wording["present"]),
            ("Absent", wording["absent"]),
            ("All messages", all_cases),
        ]
    ):
        n, hits = group["n"], group["correct"]
        printed = (Decimal(100 * hits) / n).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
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
    return f"Word title and tables I–IX checked ({checks} entries). All {len(figures)} figure images match."
