"""Render the submitted study from the immutable numerical record and checked figures."""

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from pathlib import Path

from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from layout import (
    BLACK,
    SANS,
    SERIF,
    SLATE,
    TEAL,
    WIDTH,
    Align,
    Inches,
    Pt,
    font,
    initialize,
    rule,
    spacing,
    table,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TITLE = (
    "Emotion Classification in Social Media Text Using Machine Learning: "
    "A Comparative and Reproducible Study"
)
TEAM = [
    ["Ali Ahmed Albahrani", "223010869", "Data and preprocessing"],
    ["Muhanad Alsalem", "223012114", "Evaluation and report"],
    ["Moaml Aldhneen", "223045372", "Modeling"],
]
AUTHORS = [row[0] for row in TEAM]
BYLINE = "by " + ", ".join(AUTHORS[:-1]) + " and " + AUTHORS[-1]
SOURCE_ZIP = (
    "Source_Code_" + "-".join(name.replace(" ", "_") for name in AUTHORS) + ".zip"
)
doc = initialize(f"{TITLE} {BYLINE}", ", ".join(AUTHORS))
snapshot = json.loads((HERE / "submission_manifest.json").read_text(encoding="utf-8"))
for filename, digest in snapshot["artifact_sha256"].items():
    if sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
        raise ValueError(
            f"Numerical input changed: {filename}. Verify the experiment first."
        )
metrics = snapshot["metrics"]
old = snapshot["historical"]
models = metrics["models"]
chosen = metrics["selected_model"]
labels = metrics["labels"]
audit = metrics["audit"]
profile = snapshot["profile"]
dist = metrics["distribution"]
cfg = snapshot["config"]
versions = snapshot["versions"]
hardware = snapshot["hardware"]
svm = models[chosen]
cm = svm["confusion_matrix"]
per = svm["per_class"]
test_n = sum(dist["test"])
train_n = sum(dist["train"])
fold_n = cfg["folds"]
short = {
    "Majority baseline": "Majority",
    "Logistic Regression": "Logistic",
    "Linear SVM": "Linear SVM",
    "Random Forest": "Forest",
}
if chosen != "Linear SVM" or labels != [
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise",
]:
    raise ValueError("The discussion applies only to the archived study.")


def pct(x):
    return str((Decimal(str(x)) * 100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def correct(model):
    return sum(row[i] for i, row in enumerate(model["confusion_matrix"]))


def para(text, lead=None):
    p = doc.add_paragraph()
    if p._p.getprevious() is not None and p._p.getprevious().tag.endswith("}tbl"):
        p.paragraph_format.space_before = Pt(6)
    if lead:
        p.add_run(lead + "  ").bold = True
    p.add_run(text)
    return p


def heading(text, level=2, new=False):
    p = doc.add_heading(text, level=level)
    if new:
        p.paragraph_format.page_break_before = True
        p.paragraph_format.space_before = Pt(0)
    return p


def page(text):
    # Keep the eleven numbered sections at the top of the document outline.
    top_level = text.split(" ", 1)[0].rstrip(".").isdigit()
    p = heading(text, 1 if top_level else 2, True)
    if not top_level:
        font(p.runs[0], SERIF, 16, True)


def center(text, size, face=SANS, bold=False, color=BLACK, before=0, after=6):
    p = doc.add_paragraph()
    p.alignment = Align.CENTER
    spacing(p, before, after, 1.08)
    font(p.add_run(text), face, size, bold, color)
    return p


def caption(prefix, text, above=False):
    p = doc.add_paragraph(style="Caption")
    p.paragraph_format.keep_with_next = above
    font(p.add_run(prefix + "   "), SANS, 9.5, True, TEAL)
    p.add_run(text)


def fig(number, name, text, width=WIDTH):
    filename = f"figures/{name}.png"
    if (
        sha256((ROOT / filename).read_bytes()).hexdigest()
        != snapshot["reference_only_sha256"][filename]
    ):
        raise ValueError("Use the archived submission figures for the paper.")
    p = doc.add_paragraph()
    p.alignment = Align.CENTER
    p.paragraph_format.keep_with_next = True
    spacing(p, 5, 0, 1.0)
    picture = p.add_run().add_picture(str(ROOT / filename), width=Inches(width))
    picture._inline.docPr.set("descr", text)
    caption(f"Fig. {number}", text)


def tab(number, text, headers, rows, sizes, **kwargs):
    caption(f"Table {number}", text, above=True)
    table(doc, headers, rows, sizes, **kwargs)


def equation(text):
    p = doc.add_paragraph(text, style="Equation")
    p.alignment = Align.CENTER


def cover():
    p = doc.add_paragraph()
    p.alignment = Align.CENTER
    spacing(p, 0, 6, 1.0)
    p.add_run().add_picture(str(HERE / "kfu-000.png"), width=Inches(1.48))
    center("King Faisal University", 13, SERIF, True, after=4)
    center("Course Project", 23, after=24)
    rule(center("Machine Learning (CS-415)", 22, after=3), "top", True)
    rule(center("Department of Computer Science-CCSIT", 13.5, after=30), "bottom", True)

    p = doc.add_paragraph(style="Title")
    p.alignment = Align.CENTER
    font(
        p.add_run(TITLE.split(": ")[0].replace(" Text Using", " Text\nUsing") + ":\n"),
        SERIF,
        20,
        True,
    )
    font(p.add_run(TITLE.split(": ")[1]), SERIF, 17, False)
    byline = p.add_run("\n" + BYLINE)
    font(byline, SERIF, 13.5)
    byline.italic = True
    note = center(
        "A project submitted as a requirement for the course “Machine Learning (CS-415)”",
        11,
        SERIF,
        after=26,
    )
    note.runs[0].italic = True
    table(
        doc,
        ["Student Name", "Student ID"],
        [r[:2] for r in TEAM],
        [61, 39],
        left=(0,),
        pts=11,
        padding=95,
    )
    center("Supervisor", 15, before=29, after=4)
    center("Prof. Alaa Sagheer", 18, SERIF, True)
    center("Final submission   •   December 2026", 11, SERIF, before=18)


def introduction():
    page("Abstract")
    para(
        f"Can a text classifier distinguish six emotions in short English social media posts? We compared a majority baseline, logistic regression, a linear support vector machine (SVM) and a random forest on one stratified sample of {cfg['sample_size']:,} Twitter messages from Kaggle Emotions. Of {audit['original_records']:,} source rows, {audit['retained_records']:,} unique messages remained after we excluded conflicting labels and duplicate copies. We reserved {test_n:,} messages for testing. In each of five training folds we learned term frequency–inverse document frequency (TF-IDF) weights for words and adjacent word pairs."
    )
    para(
        f"The linear SVM led cross-validation with a mean macro-F1 of {svm['cv_mean']:.4f}. It classified {correct(svm):,} of {test_n:,} held-out messages correctly ({pct(svm['accuracy'])}% accuracy) and achieved a test macro-F1 of {svm['macro_f1']:.4f}. Logistic regression reached {models['Logistic Regression']['macro_f1']:.4f}, random forest {models['Random Forest']['macro_f1']:.4f} and the majority baseline {models['Majority baseline']['macro_f1']:.4f}. An error review identified missed negation, competing emotional cues and unfamiliar spellings. The high accuracy applies to this filtered corpus. It provides limited evidence about short replies or messages from other platforms."
    )
    p = para(
        "emotion classification, social media, TF-IDF, linear SVM, macro-F1, reproducibility",
        "Keywords",
    )
    spacing(p, 1, 10, 1.1)
    heading("1. Introduction/Background", 1)
    para(
        "A complaint that describes fear may call for reassurance. A complaint that expresses anger may call for an explanation. Both could receive the same negative sentiment label. Distinguishing these responses can help researchers describe how a group reacts to an event or help service teams summarize recurring concerns."
    )
    para(
        "Short messages offer little context for this distinction. An author can be excited and afraid at the same time, quote another speaker or negate the most conspicuous word in a sentence. A classifier trained on one label per message must choose even when the language permits several readings. Its prediction describes an association with a dataset label. An individual’s internal state remains unknown."
    )
    para(
        "We use the Kaggle Emotions corpus of English Twitter messages [1] to revisit the team’s middle milestone [2]. The earlier report specified the cleaning rules, model settings and sample sizes, but omitted the individual record identifiers. We separate two questions. How closely can those published results be reconstructed? How reliably can another reader repeat the new measurements with the supplied files?"
    )
    heading("What the comparison adds")
    para(
        "We examine both model performance and the records on which it is measured. Excluding contradictory labels changes the proportion of each emotion. We quantify that change and trace errors in the single held-out set back to the terms that contributed to each decision. This separates evidence about a particular prediction from claims about the language of an entire class."
    )


def background():
    page("2. Literature Review")
    heading("Word associations and sentence context")
    para(
        "Mohammad and Turney [3] collected human judgments of word associations with emotions and polarity. A lexicon makes individual cues interpretable, but a word such as “useless” can occur inside a negated phrase. A unigram captures the word wherever it appears. A bigram can represent an adjacent modifier, with limited reach across a longer phrase."
    )
    para(
        "Saravia et al. [4] proposed CARER, a semi-supervised graph approach that combines linguistic patterns with word embeddings. Their English collection used hashtag-based supervision for eight emotions. The DAIR.AI Emotion card [5] cites this work and documents a six-label configuration. We use the card to check label order. The Kaggle file alone cannot establish the labeling history of each message."
    )
    heading("Representations and label inventories")
    para(
        "BERT learns bidirectional contextual representations before fine-tuning on a downstream task [6]. Context could matter when several emotion words appear together. GoEmotions [7] illustrates a separate design choice. Its roughly 58,000 English Reddit comments use 27 emotion categories or neutral. Different domains and label inventories preclude a direct score comparison with our six-way task. Our comparison uses the six-label Kaggle file alone."
    )
    para(
        "Joachims [8] studied support vector machines for high-dimensional text categorization. Sparse document vectors can contain many useful terms even when each message activates very few of them. This motivates a comparison of two linear classifiers with a tree ensemble on the same word features. The published studies do not establish which classifier performs best on these filtered messages. Our comparison holds the records, vocabulary rules and folds constant so that differences in data selection cannot favor one candidate."
    )
    heading("3. Problem Statement and Objectives", 1)
    para(
        "Given one English post, predict one label from sadness, joy, love, anger, fear or surprise. A system can appear accurate by favoring common emotions while missing rare ones. Our objectives address both overall performance and the errors behind it."
    )
    para(
        "First, select the classifier with the highest mean macro-F1 across the training folds. Second, compare its test scores and class errors with the middle milestone. Third, trace misclassifications to the words the model recognized and examine how well the test set represents short, unfamiliar messages."
    )
    para(
        "We judge success by improvement over the majority predictor, auditable data separation and repeatability. Accuracy describes the fraction correct. Macro-F1 gives each emotion equal influence, and the confusion matrix shows which mistakes aggregate scores conceal."
    )


def data_page():
    page("5. Experiments and Dataset")
    para(
        f"We obtained version {cfg['dataset_version']} of Emotions from Kaggle [1] on 14 December 2026. The CSV contains text (object), label (64-bit integer) and an exported integer index. We found {sum(profile['missing'].values())} missing fields. Row positions identify examples for verification. Only the text enters the vectorizer. We sampled the full file independently of the partitions described in [5]."
    )
    descriptions = [
        "Source rows",
        "Invalid labels",
        "Empty texts after cleaning",
        "Conflicting text groups",
        "Rows in conflicting groups",
        "Additional duplicates removed",
        "Unique texts retained",
    ]
    tab(
        "I",
        "Audit of the source file. Groups count distinct texts and are excluded from row arithmetic.",
        ["Stage", "Milestone [2]", "This study", "Unit"],
        [
            [
                desc,
                f"{old['audit'][k]:,}",
                f"{v:,}",
                "groups" if k == "conflicting_groups" else "rows",
            ]
            for desc, (k, v) in zip(descriptions, audit.items())
        ],
        [47, 22, 18, 13],
        left=(0, 3),
        padding=54,
    )
    heading("Which messages did the filter remove?")
    para(
        f"The source contains {profile['unique_raw_texts']:,} distinct strings and {profile['repeated_raw_texts_beyond_first']:,} repeated copies. It already has {profile['raw_conflicting_groups']:,} distinct strings with conflicting labels, the same count we observed after normalization. Every text contains only lowercase English letters and spaces. An alternative cleaner cannot recover punctuation or emoji from this file."
    )
    fig(
        2,
        "class_retention",
        "Counts before and after filtering. The percentage beside each class is its retained share.",
        6.02,
    )
    para(
        f"Filtering removed {pct(1 - dist['retained'][5] / dist['original'][5])}% of surprise rows and {pct(1 - dist['retained'][0] / dist['original'][0])}% of sadness rows. The retained joy class is {dist['retained'][1] / dist['retained'][5]:.2f} times as large as surprise. Exclusion changes the class mix and may affect how difficult the task is."
    )


def methodology():
    page("4. Methodology and Proposed Solution")
    para(
        "We use scikit-learn [9] to compare four pipelines on identical folds. Each fit learns its features only from the training portion of that fold [10]."
    )
    fig(
        1,
        "workflow",
        "The test set remains separate until cross-validation selects the winner.",
        5.55,
    )
    heading("4.1   Normalization and conflict handling")
    para(
        "We lowercase text, remove HTTP, HTTPS and www links and @mentions, keep hashtag words and replace nonletters with spaces. We collapse and trim whitespace. We retain “no” and “not” and use no stemming or lemmatization."
    )
    para(
        "We discard invalid labels and empty texts. For each normalized text, we remove the entire group if its labels conflict. Otherwise we keep the first row. This label-based filter defines the study population before splitting. It cannot be applied to a new, unlabeled message."
    )
    heading("4.2   Text representation")
    para(
        f"Each pipeline fits a word TF-IDF vectorizer [11] on unigrams and adjacent bigrams. The default tokenizer skips one-character tokens. Terms must occur in at least {cfg['tfidf']['min_df']} training documents. We cap the vocabulary at {cfg['tfidf']['max_features']:,} features. For term t with positive count c in document d, N training documents and document frequency df(t), the unnormalized weight is"
    )
    equation("w(t, d) = (1 + ln c) × [1 + ln((1 + N) / (1 + df(t)))].")
    para(
        "We scale each nonzero vector to unit length. Terms outside the fold’s fitted vocabulary have weight zero."
    )

    heading("4.3   From model selection to prediction")
    para(
        "Following Géron’s checklist [12], we give the selection function only training records, folds and settings. A separate function evaluates the holdout after selection. The prediction tool loads the winning pipeline with its cleaner, vocabulary and classifier. It shows matched terms on request and warns if none match."
    )


def setup():
    page("5.1   Experimental setup")
    heading("Sampling and model selection")
    para(
        f"With seed {cfg['seed']}, we used the first return of a shuffled, stratified train_test_split call with train_size = {cfg['sample_size']:,}. We repeated this operation within the sample with train_size = {train_n:,} and the same seed. A programmatic intersection check found no shared normalized text between training and test records. The split manifest preserves the order returned by each draw, source identifiers, labels, validation folds and text hashes."
    )
    tab(
        "II",
        "Label codes and class counts in the retained corpus and the shared split.",
        ["Code", "Emotion", "Retained", "Sample", "Train", "Test"],
        [
            [
                i,
                label.title(),
                f"{dist['retained'][i]:,}",
                f"{dist['train'][i] + dist['test'][i]:,}",
                f"{dist['train'][i]:,}",
                f"{dist['test'][i]:,}",
            ]
            for i, label in enumerate(labels)
        ]
        + [
            [
                "",
                "Total",
                f"{sum(dist['retained']):,}",
                f"{train_n + test_n:,}",
                f"{train_n:,}",
                f"{test_n:,}",
            ]
        ],
        [10, 22, 19, 17, 16, 16],
        left=(0, 1),
        padding=55,
    )
    heading("Fixed classifiers")
    para(
        "The majority predictor always returns the most frequent training label. The learned classifiers use balanced weights. In a fit with n observations, class k receives weight n / (6 × nₖ), where nₖ is its training frequency. We recompute weights from each fit’s labels before any tree bootstrapping."
    )
    para(
        "Multinomial logistic regression minimizes regularized log loss. We use L2 regularization, C = 1, the lbfgs solver and a 1,000-iteration limit. The linear SVM [13] fits six one-versus-rest decision functions with C = 1, L2 penalty, squared hinge loss, automatic primal or dual choice and at most 5,000 iterations. It predicts the largest decision score."
    )
    para(
        "Random forest aggregates 100 bootstrap trees with Gini impurity, square-root feature sampling at each split, unrestricted depth, a one-observation minimum leaf and two workers. All stochastic estimators use seed 42. Other parameters retain their library defaults."
    )
    heading("Training vocabulary")
    vocab = json.loads((HERE / "vocabulary_audit.json").read_text(encoding="utf-8"))
    para(
        f"A training-only count after the minimum document frequency filter gave {vocab['eligible']:,} eligible terms. Of these, {vocab['above_threshold']:,} occurred more than {vocab['threshold']} times. Another {vocab['tied']:,} tied at that threshold, competing for the last {vocab['kept_from_tie']:,} vocabulary slots. The saved vectorizers preserve the exact terms chosen by the library."
    )
    heading("Computing environment")
    para(
        f"The reference run used {hardware['os']} {hardware['machine']} on an AMD EPYC 9V74 with a two-CPU quota and 8 GiB memory limit. We used Python {versions['python']}, scikit-learn {versions['scikit-learn']}, NumPy {versions['numpy']}, SciPy {versions['scipy']}, pandas {versions['pandas']} and joblib {versions['joblib']}. We limited BLAS to one thread. The package pins the direct dependencies and records the complete fit settings."
    )


def cv_page():
    page("6. Final Results and Analysis")
    heading("6.1   Five-fold training comparison")
    para(
        f"Shuffled stratified five-fold cross-validation used only the {train_n:,} training records. Each fit learned from {train_n - train_n // fold_n:,} messages and predicted {train_n // fold_n:,}. Each row served once in validation. The same five partitions and the same candidate settings applied throughout. The milestone fixed all candidate settings. We performed no hyperparameter search."
    )
    tab(
        "III",
        "Validation macro-F1 for the five shared folds. The last row identifies the selected model.",
        ["Model", *[f"Fold {i + 1}" for i in range(fold_n)]],
        [
            [short[k], *[f"{x:.4f}" for x in models[k]["cv_scores"]]]
            for k in [name for name in models if name != chosen] + [chosen]
        ],
        [25, 15, 15, 15, 15, 15],
        accent=chosen,
    )
    fig(
        3,
        "cv_performance",
        "Means and population standard deviations across folds. The detail panel enlarges the range of the learned models. Error bars describe fold variation.",
    )
    heading("Scoring and selection rule")
    para(
        "For each label, TP counts true positives, FP false positives and FN false negatives. Precision measures how often a predicted class is correct. Recall measures the share of that class recovered. We assign zero to an undefined ratio."
    )
    equation("P = TP / (TP + FP)      R = TP / (TP + FN)      F1 = 2PR / (P + R)")
    para(
        "Macro-F1 averages the six class F1 values. Weighted scores average by class support. Accuracy equals the sum of diagonal confusion counts divided by the number of test messages. Cross-validation SD uses a divisor of five and does not estimate a confidence interval."
    )
    second = models["Logistic Regression"]["cv_mean"]
    para(
        f"The SVM ranked first in every fold. Its mean exceeded logistic regression by {svm['cv_mean'] - second:.4f} macro-F1. We selected it by the highest mean before evaluating any candidate on the test set. The majority predictor’s small fold SD ({models['Majority baseline']['cv_std']:.6f}) rounds to zero in Fig. 3."
    )


def heldout():
    page("6.2   Held-out model comparison")
    para(
        f"After selection, we refitted every pipeline on all {train_n:,} training rows and evaluated it on the same {test_n:,} held-out messages. The SVM made {test_n - correct(svm):,} errors. Logistic regression made {test_n - correct(models['Logistic Regression']):,} and random forest made {test_n - correct(models['Random Forest']):,}. The majority predictor assigned joy to every message."
    )
    tab(
        "IV",
        "Test results. P, R and F1 are macro averages. Percentage ties round upward.",
        ["Model", "Correct", "Accuracy", "P", "R", "F1"],
        [
            [
                short[k],
                f"{correct(v):,}",
                pct(v["accuracy"]) + "%",
                *[f"{v[f'macro_{x}']:.4f}" for x in ("precision", "recall", "f1")],
            ]
            for k, v in models.items()
        ],
        [24, 15, 19, 14, 14, 14],
        accent=chosen,
    )
    fig(
        4,
        "macro_scores",
        "Each class contributes equally. Random forest has higher macro recall than logistic regression, while logistic regression has higher macro precision.",
    )
    times = {r["model"]: r for r in snapshot["timings"]}
    tab(
        "V",
        "Support-weighted scores and elapsed seconds for the final training and prediction calls.",
        ["Model", "Precision", "Recall", "F1", "Fit (s)", "Predict (s)"],
        [
            [
                short[k],
                *[f"{v[f'weighted_{x}']:.4f}" for x in ("precision", "recall", "f1")],
                f"{times[k]['fit_seconds']:.3f}",
                f"{times[k]['predict_seconds']:.3f}",
            ]
            for k, v in models.items()
        ],
        [23, 16, 15, 14, 14, 18],
        accent=chosen,
    )
    heading("Interpreting the averages")
    para(
        "Weighted recall equals accuracy in single-label classification. Each class’s recall contributes its correct count divided by the total test size. The majority predictor illustrates why a second measure matters. It gets more than a third of messages right despite missing every example of five emotions."
    )
    para(
        "Times include TF-IDF processing and exclude cross-validation, serialization and plotting. They depend on the hardware and workload."
    )


def matrices():
    page("6.3   Where the models disagree")
    para(
        "The confusion matrices report the number of examples assigned to each predicted class. Row shading shows the share of that actual class. This allows a minority-class row to be compared with a larger row without treating the underlying counts as equally precise."
    )
    fig(
        5,
        "confusion_all",
        "Held-out counts for all four predictors. Rows show actual labels and columns show predictions. Each panel covers the same 4,000 messages.",
    )
    heading("Two different error patterns")
    rf = models["Random Forest"]["confusion_matrix"]
    para(
        f"Random forest recovered all {rf[5][5]} surprise messages but also assigned surprise to {sum(r[5] for r in rf) - rf[5][5]} messages from other classes. The SVM recovered {cm[5][5]} surprise messages and made {sum(r[5] for r in cm) - cm[5][5]} false surprise predictions. A choice based only on surprise recall would overlook this precision cost."
    )
    para(
        f"The most common SVM error was sadness predicted as joy ({cm[0][1]}), followed by joy predicted as sadness ({cm[1][0]}). Together these account for {pct((cm[0][1] + cm[1][0]) / (test_n - correct(svm)))}% of its mistakes. The two classes also account for {pct(sum(dist['test'][:2]) / test_n)}% of the test set. Large counts alone do not show that the pair is unusually difficult."
    )


def classes():
    page("6.4   Performance by emotion")
    para(
        "A class can produce many mistakes because it is common, because it is hard to retrieve, or both. Table VI separates the number of actual cases from the number missed and the number assigned incorrectly to that label."
    )
    tab(
        "VI",
        "Linear SVM on the held-out sample. Misses are false negatives. Extra calls are false positives.",
        ["Emotion", "Support", "Misses", "Extra calls", "Precision", "Recall", "F1"],
        [
            [
                name.title(),
                f"{r['support']:,}",
                r["support"] - cm[i][i],
                sum(row[i] for row in cm) - cm[i][i],
                f"{r['precision']:.4f}",
                f"{r['recall']:.4f}",
                f"{r['f1']:.4f}",
            ]
            for i, (name, r) in enumerate(per.items())
        ],
        [18, 14, 12, 16, 15, 13, 12],
        pts=9.2,
    )
    fig(
        6,
        "per_class",
        "Precision, recall and F1 of the selected model. The horizontal scale runs from 0.90 to 1.00 to resolve small differences.",
        6.04,
    )
    heading("Fear, love and surprise")
    para(
        f"Fear had the lowest F1 ({per['fear']['f1']:.4f}). Among its {per['fear']['support'] - cm[4][4]} missed cases, {cm[4][0]} went to sadness and {cm[4][1]} to joy. Love showed a different trade-off. The SVM recovered {cm[2][2]} of {per['love']['support']} love messages, but the {sum(row[2] for row in cm) - cm[2][2]} false positives gave it the lowest precision of the six labels."
    )
    para(
        f"Surprise had only {per['surprise']['support']} test examples. Changing one correct prediction to an error would move its recall by {100 / per['surprise']['support']:.2f} percentage points. For joy the same change would move recall by {100 / per['joy']['support']:.2f} points. These different resolutions matter when comparing rounded scores across classes."
    )


def historical():
    page("6.5   Comparison with the middle milestone")
    para(
        "The earlier scores come from the team’s report [2, pp. 6–8]. Its seven audit values and 24 counts by class and partition agree with this run. Among four models and six published summary measures per model, only the six majority-baseline values agree at the reported precision."
    )
    rows = []
    for k, m in models.items():
        h = old["models"][k]
        gap = abs(Decimal(str(m["accuracy"])) * 100 - Decimal(str(h["accuracy_pct"])))
        rows.append(
            [
                short[k],
                f"{h['cv_mean']:.4f}",
                f"{m['cv_mean']:.4f}",
                f"{abs(h['cv_mean'] - m['cv_mean']):.5f}",
                f"{h['accuracy_pct']:.2f}",
                f"{m['accuracy'] * 100:.3f}",
                f"{gap:.3f}",
            ]
        )
    tab(
        "VII",
        "CV macro-F1 and test accuracy (%). Gaps use full new values against printed historical values. Accuracy gaps are in percentage points.",
        ["Model", "CV old", "CV new", "Abs. gap", "Acc. old", "Acc. new", "Abs. gap"],
        rows,
        [19, 12, 13, 15, 13, 14, 14],
        pts=9.0,
        accent=chosen,
    )
    fig(
        7,
        "milestone_comparison",
        "Held-out macro-F1. The majority score agrees at four decimals. The other changes are small enough that the numerical columns are more informative than bar lengths.",
        6.05,
    )
    heading("A cell-by-cell check")
    last = old["models"][chosen]
    past = last["confusion_matrix"]

    def change(i, j):
        return f"{past[i][j]} to {cm[i][j]}"

    para(
        f"The SVM diagonal fell from {correct(last):,} to {correct(svm):,} correct. Only four cells changed. Correct sadness fell from {change(0, 0)}, while sadness classified as anger rose from {change(0, 3)}. Correct anger fell from {change(3, 3)}, while anger classified as sadness rose from {change(3, 0)}. Thus 32 of 36 counts match. Precision, recall and F1 differ for these two classes only. All six supports match, giving 18 matches in 24 per-class entries."
    )
    para(
        "Rounding cannot explain integer cell changes. The named software versions, class totals and documented cleaning rules agree. Ties at the vocabulary cutoff could matter if term ordering differed. The earlier CSV digest, row IDs, draw order, vocabulary and fitted parameters are unavailable, so we cannot determine the cause. The comparison file lists every difference."
    )


def discussion():
    page("6.6   Discussion and error analysis")
    para(
        f"The linear SVM exceeded logistic regression by {svm['macro_f1'] - models['Logistic Regression']['macro_f1']:.4f} test macro-F1 under a shared representation. Both linear models can accumulate weak contributions from several words. A tree split instead examines one feature at a time from a random subset. Sparse, distributed cues may favor the linear models here. We did not vary the tree feature budget or isolate the effect of the loss function, so this explanation remains a hypothesis."
    )
    heading("Reading four errors in context")
    para(
        "We selected four errors from Kaggle Emotions [1] after evaluation to illustrate negation, competing cues and limited vocabulary. The excerpts preserve the source spelling. The selections illustrate possible failure modes and cannot estimate how often each occurs."
    )
    examples = snapshot["qualitative"]
    tab(
        "VIII",
        "Held-out SVM errors. The gap is the predicted class score minus the supplied class score.",
        ["Row ID", "Excerpt", "Supplied", "Predicted", "Gap"],
        [
            [
                e["source_id"],
                e["excerpt"],
                e["actual"],
                e["predicted"],
                f"{e['margin']:.3f}",
            ]
            for e in examples
        ],
        [13, 42, 16, 18, 11],
        left=(0, 1, 2, 3),
        pts=9.4,
    )
    heading("Contributions to the decision score")
    para(
        "For predicted class p and supplied class y, each active feature contributes its TF-IDF value times the difference in the two class coefficients. The sum of these contributions and the intercept difference reconstructs the decision gap. A positive contribution favors the prediction. The scores have no probability interpretation."
    )
    equation("score(p) − score(y) = (bₚ − bᵧ) + Σⱼ xⱼ (wₚⱼ − wᵧⱼ)")
    first, second, third, _fourth = [x["contributions"] for x in examples]
    para(
        f"In row 137, “useless” contributes {first['useless']:+.3f} toward sadness. The full message also contains “popular” ({first['popular']:+.3f}). Retaining “not” cannot encode the entire four-word negation as a single unigram or bigram.",
        "Negation.",
    )
    para(
        f"In row 173698, “scared” contributes {second['scared']:+.3f} toward fear while “excited” contributes {second['excited']:+.3f}. In row 174030, “mad” contributes {third['mad']:+.3f} toward anger and “hurt” contributes {third['hurt']:+.3f}. Both readings have textual support. One supplied label cannot represent the mixture.",
        "Competing cues.",
    )
    para(
        f"In row 54482, only “before” and “an” survive vectorization. The spelling “examn” has no fitted feature. The intercept difference alone contributes {examples[-1]['intercept']:+.3f} toward joy. The misspelling provides no evidence about an exam to this classifier.",
        "Sparse evidence.",
    )
    para(
        "These calculations account for the model’s arithmetic on each full message. They do not resolve which label a human reader should assign. For example, an exam can evoke fear, joy or neither, and the final excerpt gives no outcome or surrounding conversation."
    )


def practice():
    page("6.7   Interpreting the accuracy in practice")
    para(
        "The submitted SVM assigns sadness to “I love you”. Its only matching features are “love”, “you” and “love you”. Recognizing the words cannot tell the classifier whether the speaker is expressing affection or recalling a loss."
    )
    counts = snapshot["wording"]
    with_cue, without = counts["present"], counts["absent"]
    para(
        "We grouped the test predictions from Table IV by the presence of “feel”, “feels”, “feeling”, “feelings” or “felt”. This analysis took place after scoring and played no role in model selection."
    )
    rows = []
    for name, group in [
        ("Present", with_cue),
        ("Absent", without),
        ("All messages", {"n": test_n, "correct": correct(svm)}),
    ]:
        n, hits = group["n"], group["correct"]
        rows.append([name, f"{n:,}", f"{hits:,}", f"{n - hits:,}", pct(hits / n) + "%"])
    tab(
        "IX",
        "Linear SVM predictions by the presence of a form of “feel” in the held-out text.",
        ["Word group", "Messages", "Correct", "Errors", "Accuracy"],
        rows,
        [29, 19, 17, 16, 19],
        accent="All messages",
        padding=72,
    )
    para(
        f"These expressions appear in {pct(with_cue['n'] / test_n)}% of the test set. Only {without['n']} messages lack them. One additional correct prediction in that small group would change its accuracy by {100 / without['n']:.2f} percentage points. We chose the grouping after seeing errors, so it cannot establish that the words cause the performance difference."
    )
    heading("Limitations and threats to validity")
    para(
        f"Filtering removed {pct(audit['conflicting_records'] / audit['original_records'])}% of source rows with conflicting labels. This can exclude difficult cases. Exact normalized texts cannot cross partitions, but paraphrases may remain. The CSV lacks punctuation, emoji, author and time information, so we cannot assess those effects. With one sample and only {dist['test'][5]} surprise cases, the scores cannot establish significance or performance on other platforms."
    )


def outcomes():
    heading("7. Project Outcomes", 1)
    items = [
        (
            "Model selection",
            f"The linear SVM led the five training folds and matched {correct(svm):,} of {test_n:,} test labels. Its test macro-F1 was {svm['macro_f1']:.4f}, compared with {models['Majority baseline']['macro_f1']:.4f} for the majority baseline.",
        ),
        (
            "Error analysis",
            "The class results and four traced decisions show where negation, mixed cues and unfamiliar spellings can mislead the model.",
        ),
        (
            "Reusable classifier",
            "The saved pipeline accepts raw English text and reports the words and phrases it recognizes.",
        ),
        (
            "Reproducibility",
            "The notebook, row identifiers, fold assignments and verification script let a reader check the comparison and trace differences from the milestone.",
        ),
    ]
    for label, detail in items:
        p = doc.add_paragraph(style="List Bullet")
        spacing(p, 0, 4, 1.08)
        font(p.add_run(label + ". "), SERIF, 11.5, True)
        font(p.add_run(detail), SERIF, 11.5)
    heading("Conclusion and future work")
    para(
        f"The SVM’s {pct(svm['accuracy'])}% accuracy supports its use as a baseline for similar posts. To assess everyday messages, future work should collect independent labels, group near-duplicates before splitting and retain context for messages with several plausible emotions."
    )


def references():
    page("8. Reference")
    lines = (HERE / "references.txt").read_text(encoding="utf-8").splitlines()
    for i, text in enumerate(lines, 1):
        p = doc.add_paragraph(style="Reference")
        fmt = p.paragraph_format
        fmt.left_indent = Inches(0.32)
        fmt.first_line_indent = Inches(-0.32)
        fmt.tab_stops.add_tab_stop(Inches(0.32))
        fmt.keep_together = True
        font(p.add_run(f"[{i}]\t"), SANS, 9.5, True, TEAL)
        detail, url, tail = text.partition("https://")
        citation, marker, doi = detail.rstrip().partition(", doi ")
        p.add_run(citation)
        if marker:
            font(p.add_run("\nDOI " + doi.rstrip(".")), SANS, 8.5, False, SLATE)
        if url:
            font(p.add_run("\n" + url + tail), SANS, 8.5, False, SLATE)


def roles():
    heading("9. Team Roles", 1)
    tasks = [
        "Data and preprocessing. Source validation, normalization and review of duplicate texts and conflicting labels.",
        "Evaluation and report. Metric comparisons, error analysis and documentation of results and limitations.",
        "Modeling. TF-IDF pipelines, classifier configuration, cross-validation and storage of fitted models.",
    ]
    table(
        doc,
        ["Group Member", "Role"],
        [[member[0], task] for member, task in zip(TEAM, tasks)],
        [30, 70],
        left=(0, 1),
        pts=9.5,
        padding=62,
    )


def appendix():
    page("10. Appendix")
    heading("A. All source code and supporting materials")
    p = doc.add_paragraph()
    url = (
        "https://colab.research.google.com/github/ThatsAli-1/ML-project/blob/main/"
        "Emotion_Classification_Project/notebooks/Emotion_Classification.ipynb"
    )
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = p.add_run("Open the completed notebook in Google Colab")
    font(run, SERIF, 11.5, True, TEAL)
    run.underline = True
    link.append(run._r)
    p._p.append(link)
    p.add_run(
        ". All outputs are saved. To rerun, choose Runtime → Run all. For the full code, extract this ZIP in 02_Source_Code."
    )

    center(SOURCE_ZIP, 9.5, "Liberation Mono", after=6)
    table(
        doc,
        ["Location in the source package", "Contents"],
        [
            [
                "run_experiment.py, config.yaml, src/",
                "Data checks, cleaning, features, training, scoring and figures",
            ],
            [
                "predict.py, saved_models/",
                "Interactive predictions and the four fitted pipelines",
            ],
            [
                "verify_results.py, tests/",
                "Reconstruction, prediction checks and automated tests",
            ],
            [
                "notebooks/, results/, figures/",
                "Executed notebook, fold assignments, scores, predictions and plots",
            ],
            [
                "report_generation/, data/README.md",
                "Paper generator, numerical record and dataset instructions",
            ],
        ],
        [45, 55],
        left=(0, 1),
        pts=9,
        padding=58,
    )
    heading("B. Dataset samples")
    para(
        "The excerpts from Kaggle Emotions [1] retain the original spelling. Row IDs start at zero after the header. Table VIII gives the predictions for each full message."
    )
    table(
        doc,
        ["Row ID", "Text excerpt", "Label code", "Supplied emotion"],
        [
            [x["source_id"], x["excerpt"], labels.index(x["actual"]), x["actual"]]
            for x in snapshot["qualitative"]
        ],
        [14, 42, 18, 26],
        left=(0, 1, 3),
        pts=9.3,
        padding=52,
    )
    heading("C. Reproduction")
    for label, command in [
        ("Offline score check", "python verify_results.py --archive-only"),
        (
            "With the original data/text.csv",
            "python verify_results.py --strict-reference",
        ),
        (
            "Retrain in a working copy",
            "python run_experiment.py --dataset data/text.csv",
        ),
        ("Verify after retraining", "python verify_results.py"),
    ]:
        p = doc.add_paragraph()
        spacing(p, 0, 3, 1.0)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(2.15))
        font(p.add_run(label + "\t"), SERIF, 10.5, True)
        font(p.add_run(command), "Liberation Mono", 9.3)


def integrity():
    heading("11. Proof of Adherence to Ethics and Integrity", 1)
    para(
        "We cite the methods and ideas we paraphrase [3]–[13]. Table VIII and Appendix B identify direct quotations by source [1] and row ID. Table VII separates earlier milestone values [2] from the scores computed here.",
        "Attribution and plagiarism prevention.",
    )
    para(
        "The dataset listing gives no explicit permission to redistribute the CSV. We supply a link and checksum, restrict quotations to short excerpts and identify records by row. A predicted label cannot establish a person’s mental state.",
        "Responsible data use.",
    )
    para(
        "We used OpenAI ChatGPT and Codex to help design and implement the pipeline, run checks, prepare figures and draft and format the report. The verifier recalculates scores from saved predictions, replays the fitted models and checks the Word tables and figures against the recorded results.",
        "AI assistance and verification.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper")
    args = parser.parse_args()
    for section in [
        cover,
        introduction,
        background,
        methodology,
        data_page,
        setup,
        cv_page,
        heldout,
        matrices,
        classes,
        historical,
        discussion,
        practice,
        outcomes,
        references,
        roles,
        appendix,
        integrity,
    ]:
        section()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    doc.save(args.output_dir / "Final_Research_Paper.docx")


if __name__ == "__main__":
    main()
