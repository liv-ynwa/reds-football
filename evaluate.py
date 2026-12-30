"""Aggregate only. Never save source rows or labels."""
import argparse
from statistics import mean
import json
from pathlib import Path
import history
from catalog import STYLE_ID, STYLES


def avg(values):
    return round(mean(values), 5) if values else None


def direction(pair):
    return (pair[0] > pair[1]) - (pair[0] < pair[1])


def scores(pairs):
    return dict(
        n=len(pairs),
        exact=sum(x == y for x, y in pairs),
        direction=sum(direction(x) == direction(y) for x, y in pairs),
        goals_mae=avg([abs(a - b) for x, y in pairs for a, b in zip(x, y)]),
    )


def evaluate(raw):
    d = history.project(raw)
    doc = json.loads(raw)

    completed = [
        f
        for f in doc["matchday"]["fixtures"]
        if f.get("actual") and f["kind"] == "played"
    ]
    pairs = [(f["score"][0], f["actual"]) for f in completed if f.get("score")]

    report = dict(
        source_sha256=d["source_sha256"],
        published_at=d["published_at"],
        coverage=history.summary(d)["counts"],
        played_in_feed=len(completed),
        primary=scores(pairs),
        fixed_draw_1_1=scores([([1, 1], y) for _, y in pairs]),
    )
    for mode, key in [("single", "state_1"), ("three", "state_3")]:
        report[key] = {}
        for kind in ("lock", "validation", "replay"):
            group = [
                (f["state"], p)
                for f in doc["archive"][mode]
                for p in f["forecasts"]
                if p["kind"] == kind and f.get("state") is not None
            ]
            report[key][kind] = dict(
                n=len(group),
                mae=avg([abs(v - p["point"]) for v, p in group]),
                in_range=sum(p["window"][0] <= v <= p["window"][1] for v, p in group),
                constant_50_mae=avg([abs(v - 50) for v, p in group]),
            )
    report["style_by_lead"] = {}
    for lead in range(1, 4):
        rows = [
            r
            for r in doc["style"]["reviews"]
            if r["horizon"] == lead and r.get("actual")
        ]
        report["style_by_lead"][str(lead)] = dict(
            n=len(rows), correct=sum(r["label"] == r["actual"] for r in rows)
        )
    return report


def local_metrics(rows):
    """User-owned holdout pairs. Values for binary tasks are probabilities in [0,1]."""
    result = {}
    if not isinstance(rows, dict) or not rows:
        raise ValueError("Provide one or more target arrays")
    for task, pairs in rows.items():
        if (
            not isinstance(pairs, list)
            or not pairs
            or any(
                not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in pairs
            )
        ):
            raise ValueError("Expected nonempty prediction and outcome pairs")
        if task == "match_score":
            if any(
                not isinstance(x, list)
                or len(x) != 2
                or any(type(n) != int or not 0 <= n <= 50 for n in x)
                for pair in pairs
                for x in pair
            ):
                raise ValueError("Expected two nonnegative integer goals per side pair")
            result[task] = scores(pairs)
            continue
        if task == "style":
            ids = {r[0] for r in STYLES}

            def label(v):
                if not isinstance(v, str) or STYLE_ID.get(v, v) not in ids:
                    raise ValueError("Unknown style class")
                return STYLE_ID.get(v, v)

            result[task] = dict(
                n=len(pairs), correct=sum(label(p) == label(y) for p, y in pairs)
            )
            continue
        if task not in set(history.UNITS).union(
            ["player", "collective", "minutes_forest"]
        ):
            raise ValueError("Unsupported task")
        binary = task in (
            "scores",
            "assist",
            "red",
            "yellow_zero",
            "player",
            "collective",
            "minutes_forest",
        )
        errors = []
        for prediction, outcome in pairs:
            history.number(
                prediction,
                -100 if task == "keeper_shot_value" else 0,
                1 if binary else 100,
            )
            history.number(outcome, -100 if task == "keeper_shot_value" else 0)
            if binary and outcome not in (0, 1):
                raise ValueError("Expected binary label")
            errors.append(
                (prediction - outcome) ** 2 if binary else abs(prediction - outcome)
            )
        result[task] = {"n": len(errors), "brier" if binary else "mae": avg(errors)}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--public-feed", type=Path)
    group.add_argument("--holdout", type=Path)
    args = cli.parse_args()
    if args.public_feed:
        report = evaluate(args.public_feed.read_bytes())
    elif args.holdout:
        report = local_metrics(json.loads(args.holdout.read_bytes()))
    else:
        report = json.loads((history.DATA / "evaluation.json").read_bytes())
    print(json.dumps(report, indent=2, allow_nan=False))
