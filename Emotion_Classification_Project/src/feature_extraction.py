"""Factories return unfitted estimators so vocabulary cannot cross folds."""

from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocessing import normalize


def make_vectorizer(config):
    """Persist the training cleaner with each vectorizer, including for raw input."""
    params = config["tfidf"].copy()
    params["ngram_range"] = tuple(params["ngram_range"])
    return TfidfVectorizer(preprocessor=normalize, lowercase=False, **params)
