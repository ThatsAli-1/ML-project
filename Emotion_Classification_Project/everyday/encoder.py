"""Use a frozen MiniLM encoder locally, with one sequence per inference call."""

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
HUB = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL = "onnx/model_quint8_avx2.onnx"
ASSETS = {
    MODEL: "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_checked(path, url, expected):
    """Read an existing verified file or download atomically. Never send input text."""
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.is_file():
        print(f"Downloading {path.name}...", flush=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            scratch = Path(temp.name)
        try:
            with urllib.request.urlopen(url, timeout=90) as src, scratch.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            if digest(scratch) != expected:
                raise ValueError(f"Unexpected download for {path.name}. Check {url}")
            os.replace(scratch, path)
        finally:
            scratch.unlink(missing_ok=True)
    if digest(path) != expected:
        raise ValueError(f"File checksum mismatch for {path}. Restore the pinned copy.")
    return path


class Encoder:
    def __init__(self, folder):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        assets = {
            name: fetch_checked(folder / Path(name).name, f"{HUB}{REV}/{name}", sha)
            for name, sha in ASSETS.items()
        }
        self.tokenizer = Tokenizer.from_file(str(assets["tokenizer.json"]))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=128)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(assets[MODEL]), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, text):
        # Single-message dynamic quantization gives the same behavior at train and prediction time.
        tokens = self.tokenizer.encode(text)
        inputs = {
            "input_ids": np.asarray([tokens.ids], dtype=np.int64),
            "token_type_ids": np.asarray([tokens.type_ids], dtype=np.int64),
            "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64),
        }
        states = self.session.run(["last_hidden_state"], inputs)[0][0]
        vector = states.mean(axis=0)
        return vector / max(np.linalg.norm(vector), 1e-12)
