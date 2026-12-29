"""Print the feature vocabulary or validate a local input and quantify coverage."""
import argparse
from pathlib import Path
import json
from run import FILES, infer
from models.forest import config


def fields(family):
    if family == "question":
        result = {}
        for model in ("player", "collective"):
            s = config("question")[model]
            result[model] = dict(
                eligible=s["eligible"],
                ratios=s["rates"],
                factors=s["features"][28:],
                threshold_limits=s["cuts"],
            )
        result["minutes_forest"] = dict(last_season=38, current_season="1..38")
        return result
    if family == "redadv":
        from models.pretrained import fields as schema

        out = schema().copy()
        out["player_stats"] = (
            out["person"] + out["keeper"] + ["clearance_blocks", "tackles"]
        )
        out["team_stats"] = sorted(set(out["team"] + out["score_team"]))
        return out
    from models.team_outlook_networks import SEGMENTS

    st = config("state_3")
    style = config("style")
    return dict(
        stats=st["stats"],
        context=st["context"],
        segments=SEGMENTS,
        extra=config("red")["extra"],
        style=style["history"],
        factors=style["factors"],
        previous_totals=style["totals"],
    )


def inspect(family, doc):
    infer(family, doc)
    spec = fields(family)
    report = {}
    warnings = []

    def count(key, rows, names):
        n = len(rows) * len(names)
        known = sum(r.get(k) is not None for r in rows for k in names)
        report[key] = dict(rows=len(rows), provided=known, possible=n)
        if known < n or not rows:
            warnings.append(key + " has omitted or missing values")

    if family == "team_outlook":
        for i, g in enumerate(doc["histories"]):
            if len(g) < 20:
                warnings.append(f"history {i} shorter than 20 matches")
            count(f"stats_{i}", [x["stats"] for x in g], spec["stats"])
            count(f"style_{i}", [x.get("style", {}) for x in g], spec["style"])
            count(
                f"segments_{i}",
                [s for x in g for s in x.get("segments", [{}] * 6)],
                spec["segments"],
            )
        for k in ("context", "factors", "extra"):
            count(k, [doc.get(k, {})], spec[k])
        count(
            "previous_totals",
            doc.get("previous_totals", [{}, {}]),
            spec["previous_totals"],
        )
    elif family == "redadv":
        for side in ("own", "opponent"):
            count(side, [x["stats"] for x in doc[side]], spec["team_stats"])
            count(
                side + "_roster",
                [r for x in doc[side] for r in x.get("roster", [])],
                spec["score_roster"],
            )
            if len(doc[side]) < 10:
                warnings.append(side + " has fewer than ten games")
        count(
            "opponent_context",
            [doc.get("opponent_context", {})],
            spec["opponent_context"],
        )
        for i, p in enumerate(doc.get("players", [])):
            extra = (
                spec["keeper"] if p["role"] == "G" else ["clearance_blocks", "tackles"]
            )
            count(
                f"player_{i}",
                [x["stats"] for x in p["history"]],
                spec["person"] + extra,
            )
            count(f"creation_{i}", [p.get("creation", {})], spec["creation"])
    else:
        for i, c in enumerate(doc.values()):
            if c["model"] == "minutes_forest":
                report[f"minutes_{i}"] = dict(
                    previous=len(c["last_season"]), current=len(c["current_season"])
                )
                warnings.append(
                    "Minutes arrays have no timestamps. Verify match order and cutoff."
                )
                continue
            count(
                f"season_{i}",
                c["season"],
                [
                    "events",
                    "exposure",
                    "minutes",
                    "starter",
                    "league",
                    "home",
                    "opponent_rank",
                    "possession",
                ],
            )
            count(f"factors_{i}", [c.get("factors", {})], spec[c["model"]]["factors"])
            if any("played_at" not in x for x in c.get("prior", []) + c["season"]):
                warnings.append(
                    f"case {i} lacks exact dates. Check chronology independently."
                )
    return dict(supplied_fields=report, warnings=warnings)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=FILES)
    cli.add_argument("input", type=Path, nargs="?")
    a = cli.parse_args()
    try:
        print(
            json.dumps(
                inspect(a.family, json.loads(a.input.read_bytes()))
                if a.input
                else fields(a.family),
                indent=2,
            )
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OSError,
        ArithmeticError,
    ) as e:
        cli.error(str(e))
