"""The four fixed candidates, in a stable tie-breaking order."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .feature_extraction import make_vectorizer

MODEL_FILES = {
    "Majority baseline": "majority.joblib",
    "Logistic Regression": "logistic.joblib",
    "Linear SVM": "linear_svm.joblib",
    "Random Forest": "forest.joblib",
}


def build_models(config):
    seed = config["seed"]
    classifiers = {
        "Majority baseline": DummyClassifier(**config["baseline"]),
        # scikit-learn 1.9 uses l1_ratio=0.0 with finite C for pure L2.
        "Logistic Regression": LogisticRegression(**config["logistic"], random_state=seed),
        "Linear SVM": LinearSVC(**config["svm"], random_state=seed),
        "Random Forest": RandomForestClassifier(**config["forest"], random_state=seed),
    }
    return {
        name: Pipeline([("tfidf", make_vectorizer(config)), ("classifier", classifier)])
        for name, classifier in classifiers.items()
    }
