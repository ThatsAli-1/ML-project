"""Inference for the separate comment model. Only load a trusted project copy."""

import json

import joblib
import numpy as np

from .corpus import LABELS, TARGETS, normalize, surface
from .encoder import BASE, Encoder, digest
from .learning import blocks, choices, combine

RELEASE = BASE / "release"


class Predictor:
    def __init__(self, folder=RELEASE, assets=BASE / ".cache" / "encoder"):
        info = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        path = folder / "classifier.joblib"
        if digest(path) != info["model_sha256"]:
            raise ValueError("Classifier checksum mismatch. Restore the complete release.")
        self.bundle = joblib.load(path)
        if (
            self.bundle["labels"] != TARGETS
            or self.bundle["threshold"] != info["threshold"]
            or self.bundle["recipe"].name != info["recipe"]
        ):
            raise ValueError("Model, labels and settings must come from the same run.")
        self.encoder = Encoder(assets) if self.bundle["recipe"].semantic else None

    def rank(self, message):
        text = surface(message)
        if not normalize(text):
            raise ValueError("Please enter a message containing English letters.")
        features = self.bundle
        semantic = np.asarray([self.encoder.encode(text)]) if self.encoder else None
        inputs = blocks(features["vectorizers"], [text], semantic)
        scores = features["classifier"].decision_function(combine(inputs, features["recipe"]))
        index, lead = choices(scores)
        return int(index[0]), float(lead[0])

    def predict(self, message, force_six=False):
        index, lead = self.rank(message)
        if not force_six and lead <= self.bundle["threshold"]:
            return None
        return LABELS[index]
