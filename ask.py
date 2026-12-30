"""Search published judgments or apply a bounded natural-language template offline."""
import json
import re
import argparse
from pathlib import Path
from models.question import predict

ROOT = Path(__file__).resolve().parent
BANK = json.loads((ROOT / "data/questions.json").read_bytes())["questions"]
RULES = [
    (
        r"will player tackles be (above|below) ([0-9.]+) times baseline",
        "player",
        "tackles",
    ),
    (
        r"will team goals be (above|below) ([0-9.]+) times baseline",
        "collective",
        "team_goals",
    ),
]


class NeedsDocument(ValueError):
    pass


def ask(prompt, inputs=None):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 250:
        raise ValueError("Expected a short question")
    q = prompt.strip().rstrip("?").casefold()
    model = None
    changes = {}
    for pattern, model_key, metric in RULES:
        m = re.fullmatch(pattern, q)
        if m:
            model = model_key
            changes = dict(
                direction="higher" if m[1] == "above" else "lower",
                threshold=float(m[2]),
                metric=metric,
            )
            break
    if q == "will minutes exceed last season":
        model = "minutes_forest"
    if model:
        if not isinstance(inputs, dict):
            raise NeedsDocument(
                "Provide the matching Question input document, or explicitly choose --demo"
            )
        cases = [
            c
            for c in inputs.values()
            if isinstance(c, dict)
            and c.get("model") == model
            and c.get("metric") == changes.get("metric")
            and (model != "collective" or c.get("family") == "TEAM")
        ]
        if len(cases) != 1:
            raise ValueError("Expected exactly one matching case and metric")
        return dict(
            mode="inference",
            model=model,
            comparison=changes,
            output=predict({**cases[0], **changes}),
        )
    if inputs is not None:
        raise ValueError("Unsupported template. See docs/question.md")
    if q == "list":
        return dict(
            mode="index",
            questions=[dict(number=x["number"], title=x["title"]) for x in BANK],
        )
    if not q:
        raise ValueError("Empty search")
    index = re.fullmatch(r"(?:question\s*|#)?(\d+)", q)
    matches = [
        x
        for x in BANK
        if (x["number"] == int(index[1]) if index else q in x["title"].casefold())
    ]
    return dict(mode="archive", matches=matches)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prompt")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true")
    group.add_argument("--input", type=Path)
    args = cli.parse_args()
    try:
        path = ROOT / "examples/question.json" if args.demo else args.input
        result = ask(args.prompt, json.loads(path.read_bytes()) if path else None)
        if args.demo:
            result["fictional_example"] = True
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as e:
        cli.error(str(e))
