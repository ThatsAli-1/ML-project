"""Render the submitted study from the immutable numerical record and checked figures."""

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from pathlib import Path
from statistics import mean, pstdev, stdev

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
    spacing,
    table,
)
from social_evidence import TITLE, read_evidence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
social, follow, selection, folds = read_evidence()
reddit = follow["GoEmotions"]
fresh = follow["Kaggle"]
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
    filename = "everyday/comparison.png" if name == "comparison" else f"figures/{name}.png"
    hashes = social["sha256"] if name == "comparison" else snapshot["reference_only_sha256"]
    if sha256((ROOT / filename).read_bytes()).hexdigest() != hashes[filename]:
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
    font(
        p.add_run(TITLE.split(": ")[0].replace(" Text Using", " Text\nUsing") + ":\n"),
        SERIF,
        23.5,
        True,
    )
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
        f"How well does a model trained on English tweets recognize emotion in everyday comments? We compared a majority baseline, logistic regression, a random forest and a linear support vector machine (SVM) on {cfg['sample_size']:,} messages sampled from the Kaggle Emotions corpus after removing duplicates and conflicting labels. The SVM with word and word-pair features led five-fold cross-validation with a mean macro-F1 of {svm['cv_mean']:.4f}. It classified {correct(svm):,} of {test_n:,} held-out messages correctly ({pct(svm['accuracy'])}%)."
    )
    para(
        f"We then trained on both Kaggle messages and Reddit comments from GoEmotions. Three-fold validation favored a linear SVM with word and character features. On 622 single-emotion Reddit comments, six-way accuracy rose from {pct(reddit['paper_svm']['accuracy'])}% to {pct(reddit['everyday']['accuracy'])}%. On a fresh Kaggle sample it fell from {pct(fresh['paper_svm']['accuracy'])}% to {pct(fresh['everyday']['accuracy'])}%. When allowed to withhold a label, the new model declined 93.50% of neutral comments and answered 68.97% of emotional comments. The best model therefore depends on the source of the messages and the cost of leaving a message unanswered."
    )
    p = para(
        "emotion classification, social media, TF-IDF, linear SVM, domain shift, abstention",
        "Keywords",
    )
    spacing(p, 1, 10, 1.1)
    heading("1   Introduction", 1)
    para(
        "A complaint that expresses fear may call for reassurance. A complaint that expresses anger may call for an explanation. Both could receive the same negative sentiment label. Distinguishing emotions in social media posts can help researchers describe how readers respond to an event or help service teams identify recurring concerns."
    )
    para(
        "Short replies often lack the context needed to make that distinction. A writer can quote another speaker, describe a surprising event without naming an emotion or simply state a fact. A system required to label every message will still name an emotion. Its output describes an association with a dataset label and cannot establish the writer’s internal state."
    )
    heading("From a benchmark to a conversation")
    para(
        "We used Kaggle Emotions [1], a collection of English Twitter messages, to reconstruct the comparison in the team’s middle milestone [2]. The earlier report recorded settings and sample sizes but omitted the row identifiers. We document what we could reproduce and examine the errors behind the aggregate score."
    )
    para(
        "A recurring expression in the test messages prompted a second experiment. We compared the original classifier with two models trained on both sources, reserving fresh tests for each. We also measured how often the interactive model returned an emotion for a neutral comment. That decision matters whenever a user can enter a sentence of their own."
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
        "BERT learns bidirectional contextual representations before fine-tuning on a downstream task [6]. Context could matter when several emotion words appear together. GoEmotions [7] illustrates a separate design choice. Its roughly 58,000 English Reddit comments use 27 emotion categories or neutral. We use a restricted subset of GoEmotions in our second experiment. We also evaluate features from a frozen sentence encoder. We did not fine-tune BERT."
    )
    para(
        "Joachims [8] studied support vector machines for high-dimensional text categorization. Sparse document vectors can contain many useful terms even when each message activates very few of them. This motivates a comparison of two linear classifiers with a tree ensemble on the same word features. The earlier text benchmarks do not predict which model will win here."
    )
    heading("3   Problem statement and research objectives", 1)
    para(
        "Our primary task assigns one label to an English message from a fixed set of six emotions. These are sadness, joy, love, anger, fear and surprise. We use accuracy to measure the fraction of correct decisions and macro-F1 to give each class equal weight."
    )
    para(
        "Which of four classifiers leads on the training folds? How closely does its test performance match the milestone? We also examine how training size and class weighting affect the selected classifier on three additional samples.",
        "Experiment 1.",
    )
    para(
        "Can a model trained on both sources improve classification of Reddit comments while retaining accuracy on Kaggle messages? We compare six-way predictions on both sources, then allow the model to abstain. We measure how many emotional comments receive an answer and how often a neutral comment receives an incorrect emotion label.",
        "Experiment 2.",
    )


def data_page():
    page("4   Kaggle dataset and exploratory analysis")
    para(
        f"We downloaded version {cfg['dataset_version']} of Emotions from Kaggle [1] on 14 December 2026. The CSV contains text (object), label (64-bit integer) and an exported integer index. We found {sum(profile['missing'].values())} missing fields. Row positions identify examples for verification. Only the text enters the vectorizer. We sampled the full file independently of the partitions in [5]."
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
    page("5   Proposed methodology for Experiment 1")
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
        f"We compute term frequency–inverse document frequency (TF-IDF) weights [11] for individual words and adjacent word pairs. The default tokenizer skips one-character tokens. Terms must occur in at least {cfg['tfidf']['min_df']} training documents. We cap the vocabulary at {cfg['tfidf']['max_features']:,} features. For term t with positive count c in document d, N training documents and document frequency df(t), the unnormalized weight is"
    )
    equation("w(t, d) = (1 + ln c) × [1 + ln((1 + N) / (1 + df(t)))].")
    para(
        "Absent terms have weight zero. Dividing each nonzero vector by its Euclidean length limits the effect of message length. Terms outside the fitted vocabulary contribute nothing. Each validation fold has a fresh vocabulary and its own document frequencies."
    )


def setup():
    page("6   Experimental setup for the primary study")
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
    heading("7.1   Model selection and held-out performance")
    para(
        f"Each of five shuffled, stratified folds used {train_n - train_n // fold_n:,} training and {train_n // fold_n:,} validation rows. For each class we count true positives (TP), false positives (FP) and false negatives (FN). We set undefined ratios to zero. Precision P and recall R determine the class F1 score."
    )
    equation("P = TP / (TP + FP)      R = TP / (TP + FN)      F1 = 2PR / (P + R)")
    tab(
        "III",
        "Training macro-F1 by fold, with the mean and population standard deviation (SD).",
        ["Model", *[f"Fold {i + 1}" for i in range(fold_n)], "Mean", "SD"],
        [
            [short[k], *[f"{x:.4f}" for x in [*m["cv_scores"], m["cv_mean"], m["cv_std"]]]]
            for k, m in models.items()
        ],
        [19, 11, 11, 11, 11, 11, 12, 11],
        pts=9.0,
        padding=59,
        accent=chosen,
    )
    para(
        f"Macro-F1 averages the six class F1 scores. The linear SVM led every fold and exceeded logistic regression by {svm['cv_mean'] - models['Logistic Regression']['cv_mean']:.4f} on average. We selected it by mean macro-F1 before scoring the test set. Fold SD describes variation across these partitions."
    )
    heading("Performance after refitting")
    para(
        f"We refitted all four pipelines on {train_n:,} messages each. Accuracy divides the sum of diagonal confusion counts by {test_n:,}. The SVM made {test_n - correct(svm)} errors, compared with {test_n - correct(models['Logistic Regression'])} for logistic regression and {test_n - correct(models['Random Forest'])} for random forest."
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
    para(
        "Weighting each class by its support makes weighted recall equal to accuracy. The majority predictor assigns joy to every message and misses all five other classes. Timings include TF-IDF processing and exclude cross-validation. They describe one CPU run."
    )


def matrices():
    page("7.2   Class errors in the primary experiment")
    fig(
        3,
        "confusion_all",
        "Held-out counts on the same 4,000 messages. Rows show actual labels and columns show predictions. Shading gives each cell’s fraction of its row.",
        5.99,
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
    rf = models["Random Forest"]["confusion_matrix"]
    para(
        f"Random forest recovered all {rf[5][5]} surprise messages and made {sum(r[5] for r in rf) - rf[5][5]} false surprise calls. The SVM recovered {cm[5][5]} with {sum(r[5] for r in cm) - cm[5][5]} false calls. Each extra error would move surprise recall by {100 / per['surprise']['support']:.2f} percentage points. Joy has over 13 times as many examples."
    )
    para(
        f"Fear had the lowest SVM F1. Of its missed cases, {cm[4][0]} went to sadness and {cm[4][1]} to joy. The most common error overall was sadness predicted as joy ({cm[0][1]} cases), followed by the reverse ({cm[1][0]}). Together these two labels account for {pct(sum(dist['test'][:2]) / test_n)}% of all test messages."
    )


def historical():
    page("7.3   Reproduction and sensitivity checks")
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
    last = old["models"][chosen]
    para(
        f"The SVM correctly classified {correct(last):,} cases in the milestone and {correct(svm):,} here. Of 36 matrix cells, 32 agree. Each of sadness and anger lost one correct decision to the other class. Rounding cannot explain count changes. The original row IDs and fitted vocabulary are unavailable, so the cause remains unresolved."
    )
    heading("Training size and class weighting")
    para(
        f"We removed all {train_n + test_n:,} primary rows and drew three disjoint stratified samples in the seed order below. Each supplied a common {test_n:,}-row test set. We nested the smaller training sets within the larger ones. Each SVM used seed 42 and learned its own vocabulary."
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
    a, b, c, d = [mean(series(n, w)) for n, w in variants]
    para(
        f"Doubling the balanced training set from 4,000 to 8,000 raised mean macro-F1 by {b - a:.4f}. Doubling it again added {c - b:.4f}. All three samples improved at both steps."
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
    para(
        f"Balancing raised macro-F1 on each sample, by {c - d:.4f} on average. Recall increased at a cost in precision. Love had the largest mean class F1 gain. These paired comparisons cover only the SVM and three draws."
    )


def errors():
    page("7.4   Why everyday sentences can be difficult")
    para(
        "We selected four errors after evaluation to illustrate negation, competing cues and limited vocabulary. The excerpts preserve the source spelling. These examples cannot establish how often each type of error occurs."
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
        f"In row 173698, “scared” contributes {second['scared']:+.3f} toward fear while “excited” contributes {second['excited']:+.3f}. In row 174030, “mad” contributes {third['mad']:+.3f} toward anger and “hurt” contributes {third['hurt']:+.3f}. Both readings have textual support. A single label hides that mixture.",
        "Competing cues.",
    )
    para(
        f"In row 54482, only “before” and “an” survive vectorization. The spelling “examn” has no fitted feature. The intercept difference alone contributes {examples[-1]['intercept']:+.3f} toward joy. This motivated the character features in Experiment 2.",
        "Sparse evidence.",
    )
    heading("How typical is a message without the word “feel”?")
    yes, no = [social["primary_slices"][name] for name in ("feel", "no_feel")]
    para(
        f"After reviewing the errors we counted messages containing the whole words “feel”, “feels”, “feeling”, “feelings” or “felt”. The SVM correctly classified {yes['correct']:,} of {yes['n']:,} messages containing one of these words and {no['correct']} of the remaining {no['n']}. The second group is small and we chose the comparison after inspecting the results. It suggests a gap in the test coverage. It cannot establish that adding a word will improve a prediction."
    )


def followup():
    page("7.5   Experiment 2 on two social media sources")
    para(
        "Following Géron’s project checklist [13], we defined the intended use as classifying short English comments. We reserved fresh test sets, selected features by cross-validation and used a separate development set to decide when to withhold an answer."
    )
    heading("Training and test partitions")
    para(
        f"We kept the {train_n:,} Kaggle training rows and added {selection['train_counts']['GoEmotions']:,} Reddit comments, including {social['neutral_training']:,} neutral examples. From the official GoEmotions partitions [7], [14] we retained only single labels matching the six emotions or neutral. We excluded the other 21 categories and all multilabel comments. Neutral provides an alternative to assigning an emotion."
    )
    para(
        "We removed masked identifiers, links and mentions, lowercased the text and kept punctuation and contractions. For duplicate detection we used the same normalization as in Section 5.1. We excluded empty keys, any key in the cleaned Kaggle corpus and contradictory Reddit training groups. We kept one example per key in training, development and test order."
    )
    para(
        "For Kaggle we excluded all 80,000 previously sampled messages, then drew a stratified test of 4,000 with seed 415. We checked for exact text overlap across partitions. The second experiment uses the original fitted SVM as its reference."
    )
    heading("Five representations on the same three folds")
    para(
        "We stratified the 33,844 training rows by both source and label (seed 42). Within each fold we fit a balanced seven-class linear SVM with C = 1, L2 regularization and squared hinge loss. We learned word TF-IDF for unigrams and bigrams (minimum frequency of two documents, cap of 40,000) and character TF-IDF for 3–5 character sequences within padded word boundaries (minimum three documents, cap of 50,000). We scaled the normalized character block by 0.6."
    )
    para(
        "For three candidates we added frozen all-MiniLM-L6-v2 features [15] using ONNX Runtime 1.23.2 on CPU. We limited each input to 128 tokens, averaged unpadded token vectors and normalized the 384-dimensional result. Each fold’s objective equally weighted the two sources’ six-class macro-F1 on emotional messages."
    )
    names = {
        "words": "Words",
        "words_chars": "Words + characters",
        "words_minilm_half": "Words + MiniLM × 0.5",
        "words_minilm": "Words + MiniLM × 1",
        "words_chars_minilm": "Words + characters + MiniLM",
    }
    rows = []
    for recipe, name in names.items():
        part = [r for r in folds if r["recipe"] == recipe]
        values = [mean(float(r[k]) for r in part) for k in ("GoEmotions", "Kaggle", "objective")]
        rows.append(
            [
                name,
                *[f"{v:.5f}" for v in values],
                f"{stdev(float(r['objective']) for r in part):.5f}",
            ]
        )
    tab(
        "XI",
        "Validation macro-F1 and sample SD of the three equally weighted fold scores.",
        ["Features", "Reddit", "Kaggle", "Mean", "Fold SD"],
        rows,
        [42, 15, 15, 14, 14],
        pts=9.2,
        padding=57,
        accent=names[selection["recipe"]],
    )
    para(
        "Words and characters led by less than 0.0001 over the combination with MiniLM. The two were effectively tied. The selected model runs without a sentence encoder."
    )


def transfer():
    page("7.6   Results on fresh messages")
    para(
        "We refitted the selected model and the words-only SVM on the full mixed training set. Each classifier had to choose one of six emotions. We excluded neutral comments from this comparison and evaluated them separately in Section 8."
    )
    fig(
        4,
        "comparison",
        "Six-way test accuracy by source. “Paper SVM” denotes the unchanged Experiment 1 model. All three classifiers saw identical messages within each source.",
        6.16,
    )
    rows = []
    for key, name in [
        ("paper_svm", "Original SVM"),
        ("mixed_words", "Mixed, words"),
        ("everyday", "Mixed, words + characters"),
    ]:
        rows.append(
            [
                name,
                f"{correct(reddit[key]):,}",
                f"{reddit[key]['macro_f1']:.4f}",
                f"{correct(fresh[key]):,}",
                f"{fresh[key]['macro_f1']:.4f}",
            ]
        )
    tab(
        "XII",
        "Correct predictions and macro-F1 on 622 emotional Reddit comments and 4,000 Kaggle messages.",
        ["Classifier", "Reddit hits", "Reddit F1", "Kaggle hits", "Kaggle F1"],
        rows,
        [33, 17, 16, 17, 17],
        pts=9.2,
        accent="Mixed, words + characters",
    )
    para(
        f"The mixed model with character features made {correct(reddit['everyday']) - correct(reddit['paper_svm'])} more correct Reddit predictions than the original SVM and {correct(fresh['paper_svm']) - correct(fresh['everyday'])} fewer correct Kaggle predictions. The resulting accuracy changes were +43.73 and −0.90 percentage points. Table IV uses a different Kaggle sample."
    )
    sub = reddit["slices"]["no_feel"]
    short_group = reddit["slices"]["short"]
    para(
        f"Among {sub['n']} Reddit comments without a form of “feel”, the correct count rose from {sub['paper_svm']} to {sub['everyday']}. Among {short_group['n']} comments with at most three words after normalization, it rose from {short_group['paper_svm']} to {short_group['everyday']}. On the {fresh['slices']['no_feel']['n']} Kaggle messages without a form of “feel”, both models got {fresh['slices']['no_feel']['everyday']} right. These subgroups can overlap."
    )


def discussion():
    page("8   Discussion")
    heading("8.1   How much did the training source matter?")
    para(
        "The primary SVM can combine evidence from many sparse word features. Each tree split examines one feature from a random subset. This difference may help explain the linear models’ advantage in Table IV. We did not vary the tree feature budget independently."
    )
    para(
        "The mixed words-only SVM made 263 more correct Reddit decisions than the original model. That comparison changes the training mix, neutral class, preprocessing and vocabulary settings together. With the same mixed training set, adding character features corrected 25 errors and introduced 16 new ones, a net gain of nine. Results varied by emotion."
    )
    rows = []
    for i, label in enumerate(labels):
        counts = [
            reddit[key]["confusion_matrix"][i] for key in ("paper_svm", "mixed_words", "everyday")
        ]
        rows.append(
            [
                label.title(),
                sum(counts[0]),
                *[r[i] for r in counts],
                pct(counts[2][i] / sum(counts[2])) + "%",
            ]
        )
    tab(
        "XIII",
        "Reddit cases classified correctly by each model. Recall refers to the selected mixed model.",
        ["Emotion", "Cases", "Original", "Mixed words", "Words + chars", "Recall"],
        rows,
        [18, 12, 15, 19, 21, 15],
        pts=9.3,
        padding=52,
    )
    para(
        "The selected model recognized 141 of 150 love comments but only 85 of 129 anger comments. Fourteen of the missed anger cases went to sadness. An overall gain therefore leaves meaningful errors for individual classes."
    )
    heading("8.2   What a user sees in interactive mode")
    para(
        f"We chose a margin on {selection['development_rows']:,} Reddit development comments, including 606 emotional ones. We tested 0 to 1 in steps of 0.05, requiring at least 50% coverage of emotional comments. We maximized micro-F1 = 2C / (A + E), where C counts correct emotion answers, A all issued labels and E all emotional messages. The winning margin was {selection['threshold']:.2f}. An emotion must strictly beat every rival, including neutral. A tie or a neutral win produces “uncertain”."
    )
    g = reddit["selective"]
    a, n = g["answered_emotions"], g["answered_neutral"]
    e, z, c = g["emotion_count"], g["neutral_count"], g["correct_emotions"]
    tab(
        "XIV",
        "Interactive decisions on the Reddit test partition. A withheld answer earns no emotion credit.",
        ["Actual group", "Cases", "Answered", "Correct labels", "Wrong labels", "Withheld"],
        [
            ["Emotional", f"{e:,}", a, c, a - c, f"{e - a:,}"],
            ["Neutral", f"{z:,}", n, 0, n, f"{z - n:,}"],
        ],
        [20, 12, 16, 19, 19, 14],
        pts=9.0,
        padding=58,
    )
    para(
        f"The model answered {pct(g['emotion_coverage'])}% of emotional comments. Among these answers, {pct(c / a)}% were correct. Including the {n} emotion labels assigned to neutral comments brings precision to {pct(g['precision'])}% ({c} of {a + n}). Across all {e} emotional comments, recall was {pct(g['recall'])}%. The model declined {pct(g['neutral_rejection'])}% of neutral comments. The margin is a score difference, so a narrow win can still yield a wrong answer."
    )


def limits():
    page("9   Limitations and threats to validity")
    para(
        f"The Kaggle file contains only lowercase letters and spaces. It excludes emoji and punctuation before our analysis begins. Filtering removed {pct(audit['conflicting_records'] / audit['original_records'])}% of rows for label conflicts before deduplication. This may exclude difficult or ambiguous messages. The source’s sampling frame and the annotation history of individual messages are uncertain.",
        "Selection bias.",
    )
    para(
        "The Reddit sample excludes mixed labels and 21 other emotion categories. Even identically named emotions may have different annotation conventions across the two sources. The training set includes Reddit comments, so these tests measure performance on unseen messages within two known sources. A third platform could yield different results.",
        "Scope of transfer.",
    )
    para(
        "Exact normalized matches cannot cross partitions, but paraphrases, templates and shared authors may remain. Sarcasm, quoted speech and references to earlier replies often require context. We could not rule out exposure to public texts during encoder pretraining.",
        "Dependence and context.",
    )
    para(
        "Class imbalance leaves few examples for some estimates, including 106 surprise messages in the primary test. The short-comment and vocabulary comparisons are exploratory. We conducted no significance tests. The very small validation gap in Table XI may change across samples or numerical libraries. Neutral prevalence affects interactive precision.",
        "Uncertainty.",
    )
    heading("10   Conclusion and future work", 1)
    para(
        f"The original linear SVM led the primary comparison with {pct(svm['accuracy'])}% accuracy and {svm['macro_f1']:.4f} macro-F1. For short comments we favor the mixed word and character SVM. Its Reddit accuracy improved substantially while its fresh Kaggle accuracy declined slightly. The interactive model withheld a label on 193 of 622 emotional comments, a cost hidden by the six-way score."
    )
    para(
        "Future work should reserve an independently annotated sample from a third platform, group related posts before splitting and retain multilabel judgments. A deployment study could choose a margin based on the relative cost of an incorrect label and an unanswered message."
    )
    heading("Reproducibility statement")
    para(
        "The source archive includes split identifiers, predictions, fitted models, both notebooks and the paper generator. In a fresh copy, install the pinned Python 3.12 dependencies and place Kaggle v1 [1] at data/text.csv. Run python verify_results.py --strict-reference to audit the archived results. Run python -m everyday.replay to rebuild the second study’s partitions and check each decision against the released models."
    )

    para(
        "To retrain, follow the two README guides. Run the second experiment before overwriting the primary files, or use two fresh copies of the archive. Its comparison requires the exact original SVM and downloads the pinned GoEmotions files and MiniLM encoder. The primary experiment runs separately with python run_experiment.py --dataset data/text.csv."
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
        matrices,
        historical,
        errors,
        followup,
        transfer,
        discussion,
        limits,
        references,
    ]:
        section()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    doc.save(args.output_dir / "Final_Research_Paper.docx")


if __name__ == "__main__":
    main()
