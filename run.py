"""Offline entry point for the three REDS model families."""

import argparse
import json
import sys
from inputs import inspect
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = {"team_outlook": "team_outlook", "redadv": "prematch", "question": "question"}


def run(family, path=None):
    doc = json.loads(
        (path or ROOT / "examples" / (FILES[family] + ".json")).read_text(
            encoding="utf-8"
        )
    )
    return infer(family, doc)


def infer(family, doc):
    if family not in FILES or not isinstance(doc, dict):
        raise ValueError("Expected a model family and an input object")
    if family == "question":
        from models.question import predict

        return {label: predict(case) for label, case in doc.items()}
    import torch

    torch.set_num_threads(1)
    if family == "team_outlook":
        from models.team_outlook import predict
    else:
        from models.pretrained import predict
    return predict(doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", nargs="?", choices=list(FILES))
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument(
        "--report",
        action="store_true",
        help="Include input coverage alongside predictions",
    )
    args = parser.parse_args()
    try:
        if args.input and not args.family:
            parser.error("Select a family for your input")
        result = {}
        for family in [args.family] if args.family else FILES:
            doc = json.loads(
                (
                    args.input or ROOT / "examples" / (FILES[family] + ".json")
                ).read_bytes()
            )
            quality = inspect(family, doc)
            if quality["warnings"] and not args.report:
                print(
                    f"{family}: {quality['recommended_use']}. Run with --report to inspect input coverage.",
                    file=sys.stderr,
                )
            output = infer(family, doc)
            result[family] = (
                dict(
                    output=output,
                    input_quality=quality,
                    fictional_example=not args.input,
                )
                if args.report
                else output
            )
        if args.family:
            result = result[args.family]
        print(json.dumps(result, indent=2, allow_nan=False))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
    ) as exc:
        parser.error(str(exc))
