"""Evaluate five-level ordinal predictions locally and emit aggregate JSON."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import evaluate
from .acpo import RADII


def summarize(data):
    """Return counts for a single evaluation set, with explicit denominators."""
    required = {"logits", "labels", "gradients"}
    if not isinstance(data, dict) or not required <= data.keys():
        raise ValueError("Expected an object with logits, labels and gradients")
    if data.keys() - required - {"offsets"}:
        raise ValueError("Unexpected field. Only logits, labels, gradients and offsets are supported")
    correct, above = evaluate(**data)
    labels = np.asarray(data["labels"], dtype=float)

    def counts(mask):
        return {
            "n": int(mask.sum()),
            "correct": int(correct[mask].sum()),
            "above": above[mask].sum(axis=0).tolist(),
        }

    return {
        "radii": RADII.tolist(),
        "overall": counts(np.ones_like(correct, dtype=bool)),
        "by_level": {str(k): counts(labels == k) for k in range(1, 6)},
    }


def main():
    parser = argparse.ArgumentParser(description="M-SAN ordinal diagnostics")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run five synthetic observations")
    evaluate_parser = commands.add_parser("evaluate", help="Summarize held-out predictions")
    evaluate_parser.add_argument("file", help="UTF-8 JSON file or - for standard input")
    args = parser.parse_args()
    if args.command == "demo":
        logits = np.arange(5)[:, None] - np.arange(4) - 0.5
        correct, above = evaluate(logits, np.arange(1, 6), [1, 3, 6, 12, 24])
        result = dict(synthetic=True, correct=int(correct.sum()), above=above.sum(axis=0).tolist())
    else:
        try:
            stream = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8-sig")
            result = summarize(json.loads(stream.lstrip("\ufeff")))
        except (ValueError, OSError, TypeError, OverflowError) as error:
            parser.error(str(error))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
