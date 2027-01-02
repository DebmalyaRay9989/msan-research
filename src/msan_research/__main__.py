"""Local CLI. Input CSVs are never overwritten."""
import argparse
import csv
import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
from . import evaluate, evaluate_holdout, summarize

FIELDS = ["group", "label", "gradient", "l1", "l2", "l3", "l4"]


def read_csv(path):
    raw = path.read_bytes()
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != FIELDS:
        raise ValueError("Expected header " + ",".join(FIELDS))
    groups, y, g, x = [], [], [], []
    for i, row in enumerate(reader, 2):
        try:
            if len(row) != 7 or not row[0].strip():
                raise ValueError
            groups.append(row[0])
            y.append(int(row[1]))
            g.append(float(row[2]))
            x.append(list(map(float, row[3:])))
        except ValueError:
            raise ValueError(f"Malformed CSV record {i}") from None
    return (x, y, g), groups, hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Five-level ordinal margin diagnostics")
    parser.add_argument("--version", action="version", version=version("msan-research"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run the original five-row demonstration")
    audit = commands.add_parser("audit", help="Evaluate a labeled CSV")
    audit.add_argument("test", type=Path)
    audit.add_argument("--calibration", type=Path)
    audit.add_argument("--mode", type=int, choices=range(6))
    audit.add_argument("--output", type=Path, help="Create a new JSON file")
    cv = commands.add_parser("grouped", help="Group-disjoint ordinal cross-validation")
    cv.add_argument("test", type=Path)
    cv.add_argument("--folds", type=int, default=5)
    cv.add_argument("--seed", type=int, default=7001)
    cv.add_argument("--mode", type=int, choices=range(6), default=5)
    cv.add_argument("--repeats", type=int, default=2000)
    cv.add_argument("--format", choices=["json","html"], default="json")
    cv.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "demo":
        logits = np.arange(5)[:, None] - np.arange(4) - 0.5
        correct, above = evaluate(logits, np.arange(1, 6), [1, 3, 6, 12, 24])
        print(json.dumps(dict(synthetic=True, correct=int(correct.sum()),
                              above=above.sum(axis=0).tolist())))
        return
    try:
        test, groups, digest = read_csv(args.test)
        inputs = {"test": digest}
        if args.command == "grouped":
            from . import grouped_evaluate, render_html
            result = grouped_evaluate(*test, groups, folds=args.folds, mode=args.mode,
                                      seed=args.seed, repeats=args.repeats)
        elif args.calibration:
            train, ids, inputs["calibration"] = read_csv(args.calibration)
            result = evaluate_holdout(train, test, ids, groups,
                                      mode=5 if args.mode is None else args.mode)
        else:
            if args.mode is not None:
                parser.error("--mode requires --calibration")
            result = {"baseline": summarize(*test)}
        report = dict(schema=1, package=version("msan-research"), python=platform.python_version(),
                      numpy=np.__version__, sha256=inputs, **result)
        payload = json.dumps(report, indent=2, allow_nan=False)
        if args.command == "grouped" and args.format == "html":
            payload = render_html(report)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                print(payload, file=stream)
        else:
            print(payload)
    except (OSError, ValueError, csv.Error, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
