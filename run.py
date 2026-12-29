"""Offline entry point for the three REDS model families."""

import argparse
import json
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
    args = parser.parse_args()
    try:
        result = (
            run(args.family, args.input)
            if args.family
            else {key: run(key) for key in FILES}
        )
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
