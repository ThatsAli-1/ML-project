"""Reproducible local feature extraction, independent of labels and fold assignment."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .encoder import Encoder


def embed(texts, cache, split):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{split}.npz"
    signature = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["sha"]) == signature and saved["features"].shape == (len(texts), 384):
                return saved["features"]
    encoder = Encoder(cache / "encoder")
    result = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, vector in enumerate(pool.map(encoder.encode, texts), 1):
            result.append(vector)
            if i % 5000 == 0:
                print(f"{split}: encoded {i}/{len(texts)}", flush=True)
    matrix = np.stack(result)
    np.savez(path, features=matrix, sha=signature)
    return matrix
