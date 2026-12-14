"""Optional check of the separately supplied Word paper against the numeric reference."""

from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from statistics import mean, pstdev
from zipfile import ZipFile

import pandas as pd
from docx import Document

from .social_evidence import RELEASE, TITLE, read_evidence


def check_paper(path, frozen):
    """Read actual text in tables I–XIV and compare embedded charts to the original PNGs."""
    document = Document(path)
    if len(document.tables) != 15:
        raise ValueError("Expected the team roster and fourteen numbered tables.")
    printed = next(p.text for p in document.paragraphs if p.style.name == "Title")
    if " ".join(printed.split()) != TITLE or document.core_properties.title != TITLE:
        raise ValueError("Incorrect cover or document title")
    reference, _, _, _ = read_evidence()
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
                match(
                    table,
                    i,
                    [alias, *four(data["cv_scores"]), *four([data["cv_mean"], data["cv_std"]])],
                )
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
    averages = []
    size = frozen["config"]["train_size"]
    for i, (n, w) in enumerate(
        [(size // 4, "balanced"), (size // 2, "balanced"), (size, "balanced"), (size, "none")]
    ):
        part = [r for r in frozen["extensions"] if r["train_size"] == n and r["weight"] == w]
        scores = [r["macro_f1"] for r in part]
        match(8, i, [f"{n:,}", w.title(), *four(scores + [mean(scores), pstdev(scores)])])
        if n == size:
            keys = ("macro_precision", "macro_recall", "macro_f1", "f1_love", "f1_surprise")
            averages.append([mean(r[k] for r in part) for k in keys])
            match(9, i - 2, [w.title(), *four(averages[-1])])
    match(9, 2, ["Difference", *[f"{x - y:+.4f}" for x, y in zip(*averages)]])
    for i, r in enumerate(frozen["qualitative"]):
        match(
            10, i, [r["source_id"], r["excerpt"], r["actual"], r["predicted"], f"{r['margin']:.3f}"]
        )
    # Reconstruct the follow-up tables from fold and row data, independently of
    # the generator, which uses the released metrics and confusion matrices.
    from sklearn.metrics import f1_score

    folds = pd.read_csv(RELEASE / "folds.csv", float_precision="round_trip")
    features = {
        "words": "Words",
        "words_chars": "Words + characters",
        "words_minilm_half": "Words + MiniLM × 0.5",
        "words_minilm": "Words + MiniLM × 1",
        "words_chars_minilm": "Words + characters + MiniLM",
    }
    for i, (key, name) in enumerate(features.items()):
        part = folds[folds.recipe == key]
        objective = (part.GoEmotions + part.Kaggle) / 2
        v = (part.GoEmotions.mean(), part.Kaggle.mean(), objective.mean(), objective.std())
        match(11, i, [name, *[f"{x:.5f}" for x in v]])

    data = pd.read_csv(RELEASE / "predictions.csv")
    emotional = data[data.label < 6]
    methods = {
        "paper_svm": "Original SVM",
        "mixed_words": "Mixed, words",
        "everyday": "Mixed, words + characters",
    }
    for i, (key, name) in enumerate(methods.items()):
        row = [name]
        for source in ("GoEmotions", "Kaggle"):
            group = emotional[emotional.source == source]
            score = f1_score(
                group.label, group[key], labels=range(6), average="macro", zero_division=0
            )
            row.extend([f"{(group.label == group[key]).sum():,}", f"{score:.4f}"])
        match(12, i, row)
    go = data[data.source == "GoEmotions"]
    for i, label in enumerate(metrics["labels"]):
        group = go[go.label == i]
        counts = [int((group[key] == i).sum()) for key in methods]
        recall = (Decimal(100 * counts[-1]) / len(group)).quantize(
            Decimal(".01"), rounding=ROUND_HALF_UP
        )
        match(13, i, [label.title(), len(group), *counts, f"{recall}%"])
    for i, (name, group) in enumerate(
        [("Emotional", go[go.label < 6]), ("Neutral", go[go.label == 6])]
    ):
        answers = group[group.answered]
        right = (answers.everyday == answers.label).sum()
        match(
            14,
            i,
            [
                name,
                f"{len(group):,}",
                len(answers),
                right,
                len(answers) - right,
                f"{len(group) - len(answers):,}",
            ],
        )
    with ZipFile(path) as archive:
        digests = {
            sha256(archive.read(n)).hexdigest()
            for n in archive.namelist()
            if n.startswith("word/media/")
        }
    figures = ["class_retention", "workflow", "confusion_all"]
    for fig in figures:
        if frozen["reference_only_sha256"][f"figures/{fig}.png"] not in digests:
            raise ValueError(f"Paper figure missing or changed: {fig}")
    if reference["sha256"]["everyday/comparison.png"] not in digests:
        raise ValueError("Missing or changed two-source comparison chart")
    return f"Word title and tables I–XIV checked ({checks} entries). All 4 research figure images match."
