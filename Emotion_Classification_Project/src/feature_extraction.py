"""Factories return unfitted estimators so vocabulary cannot cross folds."""

from sklearn.feature_extraction.text import TfidfVectorizer


def make_vectorizer(config):
    params = config["tfidf"].copy()
    params["ngram_range"] = tuple(params["ngram_range"])
    return TfidfVectorizer(**params)
