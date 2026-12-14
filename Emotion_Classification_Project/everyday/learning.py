"""Compare representations on the same folds. Keep MiniLM frozen throughout."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from .corpus import LABELS

N = len(LABELS)


@dataclass(frozen=True)
class Recipe:
    name: str
    char: float = 0
    semantic: float = 0


# A small feature-weight grid. The word block always has weight one.
RECIPES = [
    Recipe("words"),
    Recipe("words_chars", char=0.6),
    Recipe("words_minilm_half", semantic=0.5),
    Recipe("words_minilm", semantic=1),
    Recipe("words_chars_minilm", char=0.6, semantic=1),
]


def vectorizers(texts, chars=True):
    """Fit vocabulary and IDF on just this training partition."""
    word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True
    ).fit(texts)
    char = None
    if chars:
        char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=50000,
            sublinear_tf=True,
        ).fit(texts)
    return word, char


def blocks(fitted, texts, semantic):
    word, char = fitted
    return word.transform(texts), char.transform(texts) if char is not None else None, semantic


def combine(parts, recipe):
    word, char, semantic = parts
    features = [word]
    if recipe.char:
        features.append(char * recipe.char)
    if recipe.semantic:
        features.append(sparse.csr_matrix(semantic * recipe.semantic))
    return sparse.hstack(features, format="csr")


def fit_svm(parts, recipe, y):
    return LinearSVC(C=1, class_weight="balanced", dual=True, max_iter=5000, random_state=42).fit(
        combine(parts, recipe), y
    )


def choices(scores):
    """Return the best of six labels and its lead over every rival, including neutral."""
    emotion = scores[:, :N]
    top = emotion.argmax(axis=1)
    runner_up = np.partition(emotion, -2, axis=1)[:, -2]
    lead = emotion.max(axis=1) - np.maximum(runner_up, scores[:, N])
    return top, lead


def cross_validate(frame, semantic):
    """Use identical, source- and label-stratified folds for every recipe."""
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    rows = []
    strata = frame.source + frame.label.astype(str)
    for fold, (fit, val) in enumerate(folds.split(frame, strata), start=1):
        train, valid = frame.iloc[fit], frame.iloc[val]
        vecs = vectorizers(train.text)
        x = blocks(vecs, train.text, semantic[fit])
        z = blocks(vecs, valid.text, semantic[val])
        y = valid.label.to_numpy()
        for recipe in RECIPES:
            model = fit_svm(x, recipe, train.label)
            scores = model.decision_function(combine(z, recipe))
            pred, _ = choices(scores)
            result = {"recipe": recipe.name, "fold": fold}
            for source in ("GoEmotions", "Kaggle"):
                mask = (valid.source.to_numpy() == source) & (y < N)
                result[source] = f1_score(
                    y[mask], pred[mask], labels=range(N), average="macro", zero_division=0
                )
            result["objective"] = (result["GoEmotions"] + result["Kaggle"]) / 2
            rows.append(result)
            print("CV", fold, recipe.name, round(result["objective"], 5), flush=True)
        del x, z
    return pd.DataFrame(rows)


def select_recipe(cv):
    means = cv.groupby("recipe", sort=False).objective.mean()
    return next(recipe for recipe in RECIPES if recipe.name == means.idxmax())


def gate_stats(y, pred, lead, threshold):
    """A neutral comment should receive no emotion. Abstentions are not correct emotions."""
    emotion = y < N
    accepted = lead > threshold
    hit = accepted & (y == pred)
    sent, targets, correct = int(accepted.sum()), int(emotion.sum()), int(hit.sum())
    neutral = int((~emotion).sum())
    return {
        "threshold": float(threshold),
        "emotion_count": targets,
        "neutral_count": neutral,
        "answered_emotions": int((accepted & emotion).sum()),
        "answered_neutral": int((accepted & ~emotion).sum()),
        "correct_emotions": correct,
        "emotion_coverage": float((accepted & emotion).sum()) / max(targets, 1),
        "neutral_rejection": float((~accepted & ~emotion).sum()) / neutral if neutral else None,
        "precision": correct / max(sent, 1),
        "recall": correct / max(targets, 1),
        "micro_f1": 2 * correct / max(targets + sent, 1),
    }


def select_gate(y, scores):
    pred, lead = choices(scores)
    table = pd.DataFrame([gate_stats(y, pred, lead, k / 20) for k in range(21)])
    eligible = table[table.emotion_coverage >= 0.5]
    if eligible.empty:
        raise ValueError("No margin passed the minimum development coverage.")
    return float(table.loc[eligible.micro_f1.idxmax(), "threshold"]), table
