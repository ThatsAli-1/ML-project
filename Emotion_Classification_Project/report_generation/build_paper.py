"""Render the submitted study from the immutable numerical record and checked figures."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, pstdev

from layout import Align, BLACK, Inches, Pt, SANS, SERIF, SLATE, TEAL, WIDTH
from layout import font, initialize, spacing, table

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TITLE = (
    "Emotion Classification in Twitter Text Using Machine Learning: "
    "A Comparative and Reproducible Study"
)
TEAM = [
    ["Ali Ahmed Albahrani", "223010869", "Data and preprocessing"],
    ["Muhanad Alsalem", "223012114", "Evaluation and report"],
    ["Moaml Aldhneen", "223045372", "Modeling"],
]
doc = initialize(TITLE, ", ".join(row[0] for row in TEAM))
snapshot = json.loads((HERE / "submission_manifest.json").read_text(encoding="utf-8"))
for filename, digest in snapshot["artifact_sha256"].items():
    if sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Numerical input changed: {filename}. Verify the experiment first.")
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
extra = snapshot["extensions"]
seeds = cfg["extension_seeds"]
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
if chosen != "Linear SVM" or labels != ["sadness", "joy", "love", "anger", "fear", "surprise"]:
    raise ValueError("The discussion applies only to the archived study.")


def pct(x):
    return str((Decimal(str(x)) * 100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def correct(model):
    return sum(row[i] for i, row in enumerate(model["confusion_matrix"]))


def series(n, weight="balanced", score="macro_f1"):
    return [x[score] for x in extra if x["weight"] == weight and x["train_size"] == n]


def para(text, lead=None):
    p = doc.add_paragraph()
    if lead:
        p.add_run(lead + "  ").bold = True
    p.add_run(text)
    return p


def heading(text, level=2, new=False):
    p = doc.add_heading(text, level=level)
    if new:
        p.paragraph_format.page_break_before = True
        p.paragraph_format.space_before = Pt(0)


def page(text):
    heading(text, 1, True)


def center(text, size, face=SANS, bold=False, color=BLACK, before=0, after=6):
    p = doc.add_paragraph()
    p.alignment = Align.CENTER
    spacing(p, before, after, 1.08)
    font(p.add_run(text), face, size, bold, color)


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
    spacing(p, 16, 12, 1.0)
    p.add_run().add_picture(str(HERE / "kfu-000.png"), width=Inches(1.04))
    center("King Faisal University", 18, SERIF, True)
    center("Department of Computer Science – CCSIT", 11.5)
    center("Machine Learning (CS-415)", 11.5)
    center("FINAL COURSE PROJECT SUBMISSION", 10, SANS, True, TEAL, 43, 14)
    p = doc.add_paragraph(style="Title")
    p.alignment = Align.CENTER
    font(p.add_run(TITLE.split(": ")[0] + ":\n"), SERIF, 25, True)
    font(p.add_run(TITLE.split(": ")[1]), SERIF, 20, False)
    center("Project team", 12, SANS, True, before=32, after=10)
    table(
        doc,
        ["Team member", "Student ID", "Responsibility"],
        TEAM,
        [36, 21, 43],
        left=(0, 1, 2),
        pts=10.5,
        padding=119,
    )
    center("Supervisor", 10, SANS, True, TEAL, 34, 7)
    center("Prof. Alaa Sagheer", 15, SERIF, True)
    center("December 2026", 10.5, SANS, False, SLATE, 28)


def introduction():
    page("Abstract")
    para(
        f"Short messages can express several emotions at once, yet many text classifiers must assign a single label. We compared four predictors on a six-class English Twitter corpus. Of {audit['original_records']:,} messages, {audit['retained_records']:,} unique texts remained after we removed contradictory label groups and repeated copies. We drew a stratified sample of {cfg['sample_size']:,} messages and reserved {test_n:,} for testing. Each training fold learned its own term frequency–inverse document frequency (TF-IDF) representation of single words and adjacent word pairs."
    )
    para(
        f"A linear support vector machine (SVM) led five-fold cross-validation with mean macro-F1 of {svm['cv_mean']:.4f}. It classified {correct(svm):,} held-out messages correctly ({pct(svm['accuracy'])}%) and achieved macro-F1 of {svm['macro_f1']:.4f}, compared with {models['Logistic Regression']['macro_f1']:.4f} for logistic regression, {models['Random Forest']['macro_f1']:.4f} for random forest and {models['Majority baseline']['macro_f1']:.4f} for the majority predictor. On three additional, disjoint samples, the balanced SVM averaged {mean(series(16000)):.4f} macro-F1 at the same training size. The findings support a linear baseline for the retained corpus. Removing conflicting labels restricts what these scores tell us about ambiguous messages."
    )
    p = para(
        "emotion classification, social media, TF-IDF, linear SVM, macro-F1, reproducibility",
        "Keywords",
    )
    spacing(p, 1, 10, 1.1)
    heading("1   Introduction", 1)
    para(
        "A complaint that describes fear may call for reassurance. A complaint that expresses anger may call for an explanation. Both could receive the same negative sentiment label. Distinguishing these responses can help researchers describe how a group reacts to an event or help service teams summarize recurring concerns."
    )
    para(
        "Short messages offer little context for this distinction. An author can be excited and afraid at the same time, quote another speaker or negate the most conspicuous word in a sentence. A classifier trained on one label per message must choose even when the language permits several readings. Its prediction describes an association with a dataset label. An individual’s internal state remains unknown."
    )
    para(
        "We use the Kaggle Emotions corpus [1] to revisit the team’s middle milestone [2]. The earlier report specified the cleaning rules, model settings and sample sizes, but omitted the individual record identifiers. We separate two questions. How closely can those published results be reconstructed? How reliably can another reader repeat the new measurements with the supplied files?"
    )
    heading("What the comparison adds")
    para(
        "We examine both model performance and the records on which it is measured. Excluding contradictory labels changes the proportion of each emotion. We quantify that change, test the selected classifier on three new samples and trace individual errors back to the terms that contributed to its decisions. This separates evidence about a particular prediction from claims about the language of an entire class."
    )


def background():
    page("2   Literature review")
    heading("Word associations and sentence context")
    para(
        "Mohammad and Turney [3] collected human judgments of word associations with emotions and polarity. A lexicon makes individual cues interpretable, but a word such as “useless” can occur inside a negated phrase. This distinction matters for bag-of-words features. A unigram captures the word wherever it appears. A bigram can represent an adjacent modifier, with limited reach across a longer phrase."
    )
    para(
        "Saravia et al. [4] proposed CARER, a semi-supervised graph approach that combines linguistic patterns with word embeddings. Their English collection used hashtag-based supervision for eight emotions. The DAIR.AI Emotion card [5] cites this work and documents a six-label configuration. We use the card to check label order. The Kaggle file alone cannot establish the labeling history of each message."
    )
    heading("Representations and label inventories")
    para(
        "BERT learns bidirectional contextual representations before fine-tuning on a downstream task [6]. Context could matter when several emotion words appear together. GoEmotions [7] illustrates a separate design choice. Its roughly 58,000 English Reddit comments use 27 emotion categories or neutral. Different domains and label inventories preclude a direct score comparison with our six-way task. We evaluated neither BERT nor GoEmotions."
    )
    para(
        "Joachims [8] studied support vector machines for high-dimensional text categorization. Sparse document vectors can contain many useful terms even when each message activates very few of them. This motivates a comparison of two linear classifiers with a tree ensemble on the same word features. The earlier text benchmarks do not predict which model will win here."
    )
    heading("3   Problem statement and research objectives", 1)
    para(
        "Given only the text of one message, predict exactly one supplied label from sadness, joy, love, anger, fear or surprise. We ask three questions."
    )
    para(
        "Which fixed classifier has the highest mean training-fold macro-F1? How close are the new held-out scores and class errors to the milestone? On fresh samples, how do training size and inverse-frequency weighting change the SVM’s performance?"
    )
    para(
        "We judge success by improvement over the majority predictor, auditable data separation and repeatability. Accuracy describes the fraction correct. Macro-F1 gives each emotion equal influence, and the confusion matrix shows which mistakes aggregate scores conceal."
    )


def data_page():
    page("4   Dataset and exploratory analysis")
    para(
        f"We downloaded version {cfg['dataset_version']} of Emotions from Kaggle [1] on 14 December 2026. The CSV contains text (object), label (64-bit integer) and an exported integer index. We found {sum(profile['missing'].values())} missing fields. Row positions identify examples for verification. Only the text enters the vectorizer. This experiment samples the full file independently of the standard train, validation and test partitions described in [5]."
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
        1,
        "class_retention",
        "Counts before and after filtering. The percentage beside each class is its retained share.",
        6.02,
    )
    para(
        f"Filtering removed {pct(1 - dist['retained'][5] / dist['original'][5])}% of surprise rows and {pct(1 - dist['retained'][0] / dist['original'][0])}% of sadness rows. The retained joy class is {dist['retained'][1] / dist['retained'][5]:.2f} times as large as surprise. Exclusion changes the class mix and may affect how difficult the task is."
    )


def methodology():
    page("5   Proposed methodology")
    para(
        "We implemented the comparison with scikit-learn [9]. All four candidates see identical records in identical order. Sampling follows the corpus audit. Every learned transformation stays inside the training portion of the relevant split [10]."
    )
    fig(
        2,
        "workflow",
        "Primary experiment. The test branch joins the trained models only after the CV decision.",
    )
    heading("5.1   Normalization and conflict handling")
    para(
        "We lowercase each message, remove HTTP, HTTPS and www links and @mentions, strip hashtag markers and preserve alphabetic hashtag content. We replace nonletters with spaces, collapse repeated spaces and trim the ends. We retain stopwords such as “no” and “not” and apply neither stemming nor lemmatization."
    )
    para(
        "We reject labels outside the six integer codes, then empty normalized texts. If a text has more than one distinct label, we remove its entire group, including any repeated votes for one label. Among the remaining texts, we keep the first row in file order. This rule defines a restricted corpus using labels before splitting. It would be unavailable for an unlabeled incoming message."
    )
    heading("5.2   Text representation")
    para(
        f"Each pipeline fits a word TF-IDF vectorizer [11] on unigrams and adjacent bigrams. The default tokenizer skips one-character tokens. Terms must occur in at least {cfg['tfidf']['min_df']} training documents. We cap the vocabulary at {cfg['tfidf']['max_features']:,} features. For term t with positive count c in document d, N training documents and document frequency df(t), the unnormalized weight is"
    )
    equation("w(t, d) = (1 + ln c) × [1 + ln((1 + N) / (1 + df(t)))].")
    para(
        "Absent terms have weight zero. Dividing each nonzero vector by its Euclidean length limits the effect of message length. Terms outside the fitted vocabulary contribute nothing. Each validation fold has a fresh vocabulary and its own document frequencies."
    )


def setup():
    page("6   Experimental setup")
    heading("6.1   Sampling and model selection")
    para(
        f"With seed {cfg['seed']}, we used the first return of a shuffled, stratified train_test_split call with train_size = {cfg['sample_size']:,}. We repeated this operation within the sample with train_size = {train_n:,} and the same seed. A programmatic intersection check found no shared normalized text between training and test records. The split manifest preserves the order returned by each draw, source identifiers, labels, validation folds and text hashes."
    )
    tab(
        "II",
        "Label codes and class counts in the retained corpus and the primary split.",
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
    heading("6.2   Fixed classifiers")
    para(
        "The majority predictor always returns the most frequent training label. The learned classifiers use balanced weights. In a fit with n observations, class k receives weight n / (6 × nₖ), where nₖ is its training frequency. We recompute weights from each fit’s labels before any tree bootstrapping."
    )
    para(
        "Multinomial logistic regression minimizes regularized log loss. We use L2 regularization, C = 1, the lbfgs solver and a 1,000-iteration limit. The linear SVM [12] fits six one-versus-rest decision functions with C = 1, L2 penalty, squared hinge loss, automatic primal or dual choice and at most 5,000 iterations. It predicts the largest decision score."
    )
    para(
        "Random forest aggregates 100 bootstrap trees with Gini impurity, square-root feature sampling at each split, unrestricted depth, a one-observation minimum leaf and two workers. All stochastic estimators use seed 42. Other parameters retain their library defaults."
    )
    heading("6.3   Training vocabulary")
    vocab = json.loads((HERE / "vocabulary_audit.json").read_text(encoding="utf-8"))
    para(
        f"A training-only count after the minimum document frequency filter gave {vocab['eligible']:,} eligible terms. Of these, {vocab['above_threshold']:,} occurred more than {vocab['threshold']} times. Another {vocab['tied']:,} tied at that threshold, competing for the last {vocab['kept_from_tie']:,} vocabulary slots. The saved vectorizers preserve the exact terms chosen by the library."
    )
    heading("6.4   Computing environment")
    para(
        f"The reference run used {hardware['os']} {hardware['machine']} on an AMD EPYC 9V74 with a two-CPU quota and 8 GiB memory limit. We used Python {versions['python']}, scikit-learn {versions['scikit-learn']}, NumPy {versions['numpy']}, SciPy {versions['scipy']}, pandas {versions['pandas']} and joblib {versions['joblib']}. We limited BLAS to one thread. The package pins the direct dependencies and records the complete fit settings."
    )


def cv_page():
    page("7   Experimental results")
    heading("7.1   Five-fold training comparison")
    para(
        f"Shuffled stratified five-fold cross-validation used only the {train_n:,} training records. Each fit learned from {train_n - train_n // fold_n:,} messages and predicted {train_n // fold_n:,}. Each row served once in validation. The same five partitions and the same candidate settings applied throughout. We performed no hyperparameter search."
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
    page("7.2   Held-out model comparison")
    para(
        f"After selection, we refitted every pipeline on all {train_n:,} training rows and evaluated it on the same {test_n:,} held-out messages. The SVM made {test_n - correct(svm):,} errors. Logistic regression made {test_n - correct(models['Logistic Regression']):,} and random forest made {test_n - correct(models['Random Forest']):,}. The majority predictor assigned joy to every message."
    )
    tab(
        "IV",
        "Primary test results. P, R and F1 are macro averages. Percentage ties round upward.",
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
        "The timings include TF-IDF fitting or transformation and exclude cross-validation, serialization and plotting. They describe one CPU run. Other workloads and hardware can change them."
    )


def matrices():
    page("7.3   Where the models disagree")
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
    page("7.4   Performance by emotion")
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
        6.2,
    )
    heading("Fear, love and surprise")
    para(
        f"Fear had the lowest F1 ({per['fear']['f1']:.4f}). Among its {per['fear']['support'] - cm[4][4]} missed cases, {cm[4][0]} went to sadness and {cm[4][1]} to joy. Love showed a different trade-off. The SVM recovered {cm[2][2]} of {per['love']['support']} love messages, but the {sum(row[2] for row in cm) - cm[2][2]} false positives gave it the lowest precision of the six labels."
    )
    para(
        f"Surprise had only {per['surprise']['support']} test examples. Changing one correct prediction to an error would move its recall by {100 / per['surprise']['support']:.2f} percentage points. For joy the same change would move recall by {100 / per['joy']['support']:.2f} points. These different resolutions matter when comparing rounded scores across classes."
    )


def historical():
    page("7.5   Comparison with the middle milestone")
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
        "The historical matrix recovers the earlier SVM score to the reported precision. Rounding alone cannot explain integer cell changes. The three named software versions, class totals and documented cleaning rules agree. Terms tied at the feature cap could lead to different vocabularies if term ordering or tie handling differed. The earlier CSV digest, row IDs, exact draw order, vocabulary and fitted parameters are unavailable. We cannot test that explanation or identify specific messages that changed. The companion comparison file lists every difference."
    )


def extensions():
    page("7.6   Sensitivity to sampling and training size")
    para(
        f"We excluded all {train_n + test_n:,} primary records from the additional experiments. From the remaining {audit['retained_records'] - train_n - test_n:,} rows, we drew three disjoint stratified samples in the order of seeds {seeds[0]}, {seeds[1]} and {seeds[2]}. Each draw used the previous draw’s shuffled complement. Each new sample supplied a fresh {test_n:,}-row test set shared by four SVM variants."
    )
    para(
        "The new seeds control sampling and splitting. The model seed stays at 42. The 4,000 training rows formed a subset of the 8,000, which in turn formed a subset of the 16,000. Each fit learned its own TF-IDF representation. These twelve fits used the model family specified by the earlier milestone and had no role in the primary selection."
    )
    variants = [(4000, "balanced"), (8000, "balanced"), (16000, "balanced"), (16000, "none")]
    rows = []
    for n, w in variants:
        x = series(n, w)
        rows.append(
            [f"{n:,}", w.title(), *[f"{v:.4f}" for v in x], f"{mean(x):.4f}", f"{pstdev(x):.4f}"]
        )
    tab(
        "VIII",
        "Test macro-F1 on the three additional samples. SD describes these three values.",
        ["Train", "Weights", *[f"Seed {i}" for i in seeds], "Mean", "SD"],
        rows,
        [13, 17, 14, 14, 14, 14, 14],
        left=(0, 1),
        pts=9.4,
    )
    heading("How much did more training data help?")
    a, b, c, d = [mean(series(n, w)) for n, w in variants]
    para(
        f"Mean macro-F1 increased by {b - a:.4f} from 4,000 to 8,000 training texts and by {c - b:.4f} from 8,000 to 16,000. All three samples improved at both steps. The improvement did not extend uniformly to each emotion. Mean surprise F1 changed from {mean(series(8000, score='f1_surprise')):.4f} at 8,000 to {mean(series(16000, score='f1_surprise')):.4f} at 16,000."
    )
    columns = ["macro_precision", "macro_recall", "macro_f1", "f1_love", "f1_surprise"]
    values = [[mean(series(16000, w, k)) for k in columns] for w in ("balanced", "none")]
    tab(
        "IX",
        "Weighting comparison on identical 16,000-row training sets. Values average the three samples.",
        ["Weights", "Macro P", "Macro R", "Macro F1", "Love F1", "Surprise F1"],
        [[name, *[f"{v:.4f}" for v in row]] for name, row in zip(["Balanced", "None"], values)]
        + [["Difference", *[f"{x - y:+.4f}" for x, y in zip(*values)]]],
        [19, 15, 15, 17, 15, 19],
        pts=9.3,
    )
    heading("How did weighting change the result?")
    para(
        f"Balancing raised macro-F1 in each sample, by {c - d:.4f} on average. Mean recall increased and precision decreased. Love had the largest mean class F1 gain. The comparison pairs variants within each sample, but sampling changes both the training and test texts. Three draws cannot establish a population effect or the stability of the other classifiers."
    )
    changes = [x - y for x, y in zip(series(16000), series(16000, "none"))]
    para(
        f"The smallest paired macro-F1 gain was {min(changes):.4f} and the largest was {max(changes):.4f}. Each gain compares two fits that used the same messages and differed only in class weights. Training-size comparisons also change the fitted vocabulary, so their gains combine shifts in features and in classifier estimates."
    )


def discussion():
    page("8   Discussion")
    para(
        f"The linear SVM exceeded logistic regression by {svm['macro_f1'] - models['Logistic Regression']['macro_f1']:.4f} test macro-F1 under a shared representation. Both linear models can accumulate weak contributions from several words. A tree split instead examines one feature at a time from a random subset. Sparse, distributed cues may favor the linear models here. We did not vary the tree feature budget or isolate the effect of the loss function, so this explanation remains a hypothesis."
    )
    heading("8.1   Reading four errors in context")
    para(
        "We selected four errors after evaluation to illustrate negation, competing cues and limited vocabulary. The excerpts preserve the source spelling. The selections illustrate possible failure modes and cannot estimate how often each occurs."
    )
    examples = snapshot["qualitative"]
    tab(
        "X",
        "Held-out SVM errors. The gap is the predicted class score minus the supplied class score.",
        ["Row ID", "Excerpt", "Supplied", "Predicted", "Gap"],
        [
            [e["source_id"], e["excerpt"], e["actual"], e["predicted"], f"{e['margin']:.3f}"]
            for e in examples
        ],
        [13, 42, 16, 18, 11],
        left=(0, 1, 2, 3),
        pts=9.4,
    )
    heading("8.2   Contributions to the decision score")
    para(
        "For predicted class p and supplied class y, each active feature contributes its TF-IDF value times the difference in the two class coefficients. The sum of these contributions and the intercept difference reconstructs the decision gap. A positive contribution favors the prediction. The scores have no probability interpretation."
    )
    equation("score(p) − score(y) = (bₚ − bᵧ) + Σⱼ xⱼ (wₚⱼ − wᵧⱼ)")
    first, second, third, fourth = [x["contributions"] for x in examples]
    para(
        f"In row 137, “useless” contributes {first['useless']:+.3f} toward sadness. The full message also contains “popular” ({first['popular']:+.3f}). Retaining “not” cannot encode the entire four-word negation as a single unigram or bigram.",
        "Negation.",
    )
    para(
        f"In row 173698, “scared” contributes {second['scared']:+.3f} toward fear while “excited” contributes {second['excited']:+.3f}. In row 174030, “mad” contributes {third['mad']:+.3f} toward anger and “hurt” contributes {third['hurt']:+.3f}. Both readings have textual support. One supplied label cannot represent the mixture.",
        "Competing cues.",
    )
    para(
        f"In row 54482, only “before” and “an” survive vectorization. The spelling “examn” has no fitted feature. The intercept difference alone contributes {examples[-1]['intercept']:+.3f} toward joy. This is a useful case for a future character-level model.",
        "Sparse evidence.",
    )
    para(
        "These calculations account for the model’s arithmetic on each full message. They do not resolve which label a human reader should assign. For example, an exam can evoke fear, joy or neither, and the final excerpt gives no outcome or surrounding conversation."
    )


def limits():
    page("9   Limitations and threats to validity")
    para(
        "The source represents English messages available through one preprocessed release. Its sampling frame and record-level annotation process are incompletely documented. Repeated phrases may make this corpus easier than current social-media traffic. The available fields cannot support evaluation across authors, events or time.",
        "Corpus selection.",
    )
    para(
        f"Removing all contradictory groups excludes {pct(audit['conflicting_records'] / audit['original_records'])}% of source rows before deduplication. This label-dependent selection may disproportionately remove ambiguous or difficult examples. Exact normalized matches cannot cross partitions. Paraphrases, near-duplicates and repeated templates may remain. We did not quantify these forms of overlap.",
        "Ambiguity and overlap.",
    )
    para(
        "The CSV provides no punctuation or emoji to test. Sarcasm may depend on context outside the message. A token vocabulary cannot represent every spelling variant. A single target also obscures mixed emotions. These limitations constrain how scores can be interpreted even when the input is classified exactly as annotated.",
        "Language and context.",
    )
    para(
        "The primary comparison uses one sample, one configuration per candidate and a small surprise test class. The additional samples cover only the SVM. No test of statistical significance was conducted. The historical report lacks a record-level manifest, so the original experiment cannot be reconstructed with certainty.",
        "Evaluation scope.",
    )
    heading("10   Conclusion and future work", 1)
    para(
        f"The training-only selection rule favored the linear SVM. It reached {pct(svm['accuracy'])}% accuracy and {svm['macro_f1']:.4f} macro-F1 on the cleaned primary test sample. New samples supported the value of more training data, and balancing improved recall at a cost in precision. These results support the SVM as a baseline for comparable single-label English text."
    )
    para(
        "A useful next study would group near-duplicate messages before splitting, collect independent annotations for conflicting texts and evaluate mixed labels explicitly. Character features could address unseen spellings. Testing punctuation, emoji and temporal generalization requires a separately licensed corpus that retains those signals and dates."
    )
    heading("Reproducibility statement")
    para(
        "The separate source archive includes frozen paper inputs, ordered row IDs, fold assignments, predictions and fitted pipelines. Obtain Kaggle v1 [1] as data/text.csv, install the pinned requirements, then follow the README to verify the archive and retrain. Run run_experiment.py with the dataset path, then run verify_results.py. The verifier independently reconstructs scores from saved predictions and compares the results to the frozen manifest. We repeated the primary computation and obtained identical split, prediction and metric files."
    )


def references():
    page("References")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper")
    args = parser.parse_args()
    for section in [
        cover,
        introduction,
        background,
        data_page,
        methodology,
        setup,
        cv_page,
        heldout,
        matrices,
        classes,
        historical,
        extensions,
        discussion,
        limits,
        references,
    ]:
        section()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    doc.save(args.output_dir / "Final_Research_Paper.docx")


if __name__ == "__main__":
    main()
