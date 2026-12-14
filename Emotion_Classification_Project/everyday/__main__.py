"""Run the optional comment classifier with python -m everyday."""

import argparse
from pathlib import Path

from predict import EXAMPLES, load_selected, predict_emotion

from .encoder import BASE
from .predictor import RELEASE, Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--text", help="Classify one English message")
    mode.add_argument(
        "--interactive", action="store_true", help="Prompt for input until :quit (default)"
    )
    mode.add_argument("--examples", action="store_true", help="Try six demonstration sentences")
    parser.add_argument("--compare", action="store_true", help="Also show the original paper SVM")
    parser.add_argument(
        "--model-dir", type=Path, default=RELEASE, help="A trusted experiment output folder"
    )
    parser.add_argument(
        "--assets", type=Path, default=BASE / ".cache" / "encoder", help="MiniLM asset directory"
    )
    parser.add_argument(
        "--force-six",
        action="store_true",
        help="Require an emotion even on ambiguous or neutral input, for comparison only",
    )
    args = parser.parse_args()
    try:
        updated = Predictor(args.model_dir, args.assets)
        original = load_selected() if args.compare else None
    except ImportError as exc:
        parser.error(
            f"Install the extra dependencies with python -m pip install -r everyday/requirements.txt ({exc})"
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    def report(text):
        label = updated.predict(text, force_six=args.force_six)
        if original is not None:
            print("Paper SVM:", predict_emotion(original, text))
        if label is None:
            print("Everyday: uncertain. There is no clear lead for one emotion.")
        else:
            print("Everyday (forced):" if args.force_six else "Everyday:", label)

    if args.examples:
        for s in EXAMPLES:
            print(s)
            report(s)
    elif args.text is not None:
        try:
            report(args.text)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        print("Enter an English message. Type :quit to finish.")
        while True:
            try:
                line = input("> ").strip()
                if line.lower() == ":quit":
                    break
                if line:
                    report(line)
            except (EOFError, KeyboardInterrupt):
                break
            except ValueError as exc:
                print(exc)


if __name__ == "__main__":
    main()
