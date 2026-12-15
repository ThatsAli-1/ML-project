"""Post hoc inspection of tied training frequencies at the vocabulary limit."""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


def inspect_cutoff(train, fitted_vectorizer):
    """Count eligible terms before the cap, using only the training set."""
    settings = fitted_vectorizer.get_params()
    keys = (
        "analyzer",
        "ngram_range",
        "min_df",
        "token_pattern",
        "stop_words",
        "lowercase",
        "preprocessor",
    )
    counter = CountVectorizer(**{k: settings[k] for k in keys})
    counts = counter.fit_transform(train["text"])
    frequencies = np.asarray(counts.sum(axis=0)).ravel()
    cap = settings["max_features"]
    cutoff = int(np.sort(frequencies)[-cap])
    selected = set(fitted_vectorizer.vocabulary_)
    terms = counter.get_feature_names_out()
    above = set(terms[frequencies > cutoff])
    tied = set(terms[frequencies == cutoff])
    if len(selected) != cap or not above <= selected <= above | tied:
        raise ValueError("Fitted vocabulary is inconsistent with the training frequency cutoff.")
    return {
        "eligible": len(terms),
        "cap": cap,
        "threshold": cutoff,
        "above_threshold": len(above),
        "tied": len(tied),
        "kept_from_tie": len(tied & selected),
    }
