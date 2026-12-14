"""Classify single sentences with the model selected by training CV."""

import argparse
import json
from pathlib import Path

import joblib

from src.data_loader import LABELS
from src.models import MODEL_FILES
from src.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
EXAMPLES = [
    "I feel so sad and lonely today.",
    "I am so happy that I passed my exam!",
    "I love my family and feel so loved.",
    "I feel furious and angry about the delay.",
    "I am terrified and feel scared.",
    "I feel amazed and surprised by this gift.",
]


def load_selected():
    results = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    path = ROOT / "saved_models" / MODEL_FILES[results["selected_model"]]
    return joblib.load(path)


def predict_emotion(pipeline, text):
    cleaned = normalize(text)
    if not cleaned:
        raise ValueError("Please enter text containing English letters.")
    return LABELS[int(pipeline.predict([cleaned])[0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--text", help="Classify one message")
    mode.add_argument(
        "--interactive", action="store_true", help="Read sentences until :quit or EOF"
    )
    mode.add_argument(
        "--examples", action="store_true", help="Classify six demonstration sentences"
    )
    args = parser.parse_args()
    try:
        pipeline = load_selected()
    except FileNotFoundError:
        parser.error("Missing fitted model or results. Run run_experiment.py first.")
    if args.text is not None:
        try:
            print("Predicted emotion:", predict_emotion(pipeline, args.text))
        except ValueError as error:
            parser.error(str(error))
    elif args.examples:
        for message in EXAMPLES:
            print(f"{message} -> {predict_emotion(pipeline, message)}")
    else:
        print("Enter a sentence at a time. Type :quit to exit.")
        while True:
            try:
                message = input("> ")
            except (EOFError, KeyboardInterrupt):
                break
            if message.strip().lower() == ":quit":
                break
            try:
                print("Predicted emotion:", predict_emotion(pipeline, message))
            except ValueError as error:
                print(error)


if __name__ == "__main__":
    main()
