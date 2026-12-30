"""Print the feature vocabulary or validate a local input and quantify coverage."""
import argparse
from pathlib import Path
import json
from datetime import datetime, timezone
import math
from catalog import FAMILIES, STYLE_LABELS
from models.columns import SEGMENTS

from models.forest import config
from hashlib import sha256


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
        root = Path(__file__).resolve().parent
        data = (root / "models/inputs.json").read_bytes()
        manifest = dict(
            line.split("  ", 1)[::-1]
            for line in (root / "SHA256SUMS").read_text().splitlines()
        )
        if sha256(data).hexdigest() != manifest["models/inputs.json"]:
            raise ValueError("Input contract checksum mismatch")
        out = json.loads(data)
        out["player_stats"] = (
            out["person"] + out["keeper"] + ["clearance_blocks", "tackles"]
        )
        out["team_stats"] = sorted(set(out["team"] + out["score_team"]))
        return out

    st = config("state_3")
    style = config("style")
    return dict(
        classes=STYLE_LABELS,
        stats=st["stats"],
        context=st["context"],
        segments=SEGMENTS,
        extra=config("red")["extra"],
        style=style["history"],
        factors=style["factors"],
        previous_totals=style["totals"],
    )


class InputError(ValueError):
    def __init__(self, path, expected):
        self.path = path
        self.expected = expected
        super().__init__(f"{path}: expected {expected}")


def shape(row, path, required, optional=()):
    require(isinstance(row, dict), path, "object")
    for key in required:
        require(key in row, path + "." + key, "required field")
    require(
        not row.keys() - set(required) - set(optional),
        path,
        "only documented fields. Check inputs.py for the field list",
    )


def require(ok, path, expected):
    if not ok:
        raise InputError(path, expected)


def timestamp(value, path):
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        require(dt.utcoffset() is not None, path, "timezone")
        return dt.astimezone(timezone.utc)
    except (TypeError, AttributeError, ValueError):
        raise InputError(path, "ISO timestamp with timezone") from None


def inspect(family, doc):
    require(family in FAMILIES, "family", "one of " + ", ".join(FAMILIES))
    counts, warnings = {}, []

    def numeric(v, loc):
        require(
            v is None
            or (type(v) in (int, float) and abs(v) <= 1e9 and math.isfinite(v)),
            loc,
            "finite number or null",
        )

    def validate_row(row, allowed, loc):
        require(
            isinstance(row, dict) and not row.keys() - set(allowed),
            loc,
            "only documented numeric fields",
        )
        for k, v in row.items():
            numeric(v, loc + "." + k)

    def count(key, rows, fields):
        allowed = set(fields)
        n = 0
        for i, row in enumerate(rows):
            loc = (
                key
                if key in ("extra", "factors", "context.overrides", "opponent_context")
                or key.endswith(".creation")
                else f"{key}[{i}]"
            )
            validate_row(row, allowed, loc)
            n += sum(v is not None for v in row.values())
        counts[key] = dict(provided=n, possible=len(rows) * len(allowed))
        if not n:
            warnings.append(key + " has no supplied observations")

    def history(rows, key, fields, date_key):
        require(isinstance(rows, list) and rows, key, "earlier games")
        prev = None
        for i, r in enumerate(rows):
            loc = f"{key}[{i}]"
            require(isinstance(r, dict), loc, "object")
            shape(
                r,
                loc,
                [date_key, "available_at", "stats"],
                ["style", "segments", "base_possession"]
                if family == "team_outlook"
                else (["roster"] if key in ("own", "opponent") else []),
            )
            d = timestamp(r.get(date_key), loc + "." + date_key)
            if family == "team_outlook" or key in ("own", "opponent"):
                require(
                    d.date() < kickoff.date(),
                    loc + "." + date_key,
                    "earlier than the UTC fixture day",
                )
            a = timestamp(r.get("available_at"), loc + ".available_at")
            require(
                d <= a < origin,
                loc + ".available_at",
                "played time <= available_at < as_of",
            )
            require(
                prev is None or prev < d,
                loc + "." + date_key,
                "strictly increasing dates",
            )
            prev = d
            values = r.get("stats")
            require(
                isinstance(values, dict)
                and any(v is not None for v in values.values()),
                loc + ".stats",
                "at least one observation",
            )
            validate_row(values, fields, loc + ".stats")
        count(key + ".stats", [r["stats"] for r in rows], fields)

    require(isinstance(doc, dict), "$", "object")
    if family == "question":
        return question_report(doc)
    origin = timestamp(doc.get("as_of"), "as_of")
    if family == "team_outlook":
        histories = doc.get("histories")
        fixtures = doc.get("fixtures")
        require(
            isinstance(histories, list) and len(histories) == 4,
            "histories",
            "four streams",
        )
        require(
            isinstance(fixtures, list) and len(fixtures) == 3, "fixtures", "three games"
        )
        prev = origin
        for i, f in enumerate(fixtures):
            require(
                isinstance(f, dict) and type(f.get("home")) is bool,
                f"fixtures[{i}].home",
                "boolean",
            )
            next_date = timestamp(f.get("kickoff"), f"fixtures[{i}].kickoff")
            require(
                next_date > prev,
                f"fixtures[{i}].kickoff",
                "increasing kickoff after as_of",
            )
            prev = next_date
        segments = SEGMENTS
        shape(
            doc,
            "$",
            ["histories", "fixtures", "as_of"],
            ["extra", "previous_totals", "context", "factors"],
        )
        kickoff = timestamp(fixtures[0]["kickoff"], "fixtures[0].kickoff")
        style = config("style")
        state = config("state_3")
        for i, rows in enumerate(histories):
            key = f"histories[{i}]"
            history(rows, key, state["stats"], "date")
            if len(rows) < 20:
                warnings.append(key + " shorter than 20 matches")
            for j, r in enumerate(rows):
                loc = f"{key}[{j}]"
                require(
                    isinstance(r.get("segments", []), list)
                    and ("segments" not in r or len(r["segments"]) == 6),
                    loc + ".segments",
                    "six chronological objects",
                )
                if "base_possession" in r:
                    numeric(r["base_possession"], loc + ".base_possession")
                validate_row(r.get("style", {}), style["history"], loc + ".style")
                for h, segment in enumerate(r.get("segments", [])):
                    validate_row(segment, segments, f"{loc}.segments[{h}]")
            if i < 2:
                count(
                    key + ".style",
                    [r.get("style", {}) for r in rows[-10:]],
                    style["history"],
                )
                parts = []
                for j, row in enumerate(rows):
                    seg = row.get("segments", [{}] * 6)
                    require(
                        isinstance(seg, list) and len(seg) == 6,
                        f"{key}[{j}].segments",
                        "six segments",
                    )
                    parts.extend(seg)
                count(key + ".segments", parts, segments)
        count("factors", [doc.get("factors", {})], style["factors"])
        totals = doc.get("previous_totals", [{}, {}])
        require(
            isinstance(totals, list) and len(totals) == 2,
            "previous_totals",
            "two team summaries",
        )
        count("previous_totals", totals, style["totals"])
        if not counts["factors"]["provided"]:
            warnings.append(
                "Style lacks season factors. Use as a software demonstration only."
            )
        context = doc.get("context", {})
        count("context.overrides", [context], state["context"])
        for target in ("state_1", "state_3"):
            auto = {
                "own_days_since_last",
                "opp1_home",
                "opp2_home",
                "opp3_home",
                "three_home_count",
                "three_span_days",
            }
            names = {k for k in config(target)["context"] if "_ew" not in k} - auto
            count(
                target + ".external_context",
                [{k: context.get(k) for k in names}],
                names,
            )
        extra = doc.get("extra", {})
        count("extra", [extra], config("red")["extra"])
        for model in ("red", "yellow_any", "yellow_count"):
            enabled = config(model)["enabled"]
            count(
                model + ".enabled_extra", [{k: extra.get(k) for k in enabled}], enabled
            )
    else:
        shape(
            doc,
            "$",
            ["as_of", "kickoff", "home", "own", "opponent"],
            ["players", "opponent_context"],
        )
        kickoff = timestamp(doc["kickoff"], "kickoff")
        spec = fields(family)
        require(
            timestamp(doc.get("kickoff"), "kickoff") > origin, "kickoff", "after as_of"
        )
        require(type(doc.get("home")) is bool, "home", "boolean")
        for side in ("own", "opponent"):
            rows = doc.get(side)
            history(rows, side, spec["team"] + spec["score_team"], "played_at")
            if len(rows) < 10:
                warnings.append(side + " has fewer than ten games")
            rosters = []
            for i, r in enumerate(rows):
                require(
                    isinstance(r.get("roster", []), list),
                    f"{side}[{i}].roster",
                    "array",
                )
                rosters.extend(r.get("roster", []))
            count(side + ".roster", rosters, spec["score_roster"])
        count(
            "opponent_context",
            [doc.get("opponent_context", {})],
            spec["opponent_context"],
        )
        require(isinstance(doc.get("players", []), list), "players", "array")
        for i, p in enumerate(doc.get("players", [])):
            loc = f"players[{i}]"
            require(
                isinstance(p, dict) and p.get("role") in tuple("GDMFU"),
                loc + ".role",
                "G, D, M, F or U",
            )
            shape(p, loc, ["name", "role", "history"], ["creation", "slots"])
            require(isinstance(p["name"], str), loc + ".name", "display text")
            common = spec["person"]
            relevant = common + (
                spec["keeper"] if p["role"] == "G" else ["clearance_blocks", "tackles"]
            )
            history(
                p.get("history"),
                loc + ".history",
                common + spec["keeper"] + ["clearance_blocks", "tackles"],
                "played_at",
            )
            counts.pop(loc + ".history.stats")
            count(
                loc + ".role_stats",
                [{k: r["stats"].get(k) for k in relevant} for r in p["history"]],
                relevant,
            )
            count(loc + ".creation", [p.get("creation", {})], spec["creation"])
            require(isinstance(p.get("slots", {}), dict), loc + ".slots", "object")
            for metric, slot in p.get("slots", {}).items():
                require(
                    metric
                    in (
                        "scores",
                        "assist",
                        "tackles",
                        "key_passes",
                        "clearance_blocks",
                        "keeper_shot_value",
                    ),
                    loc + ".slots",
                    "player metric keys",
                )
                size = len(config(metric)["members"][0]["identity.weight"])
                require(
                    type(slot) is int and 0 <= slot < size,
                    loc + ".slots." + metric,
                    f"integer from 0 to {size-1}. Omit slots for an unknown player",
                )
            warnings.append(
                loc
                + (
                    " uses anonymous slots for sensitivity testing"
                    if p.get("slots")
                    else " uses the unknown player representation"
                )
            )
    missing = [
        k
        for k, v in counts.items()
        if v["provided"] < v["possible"] or not v["possible"]
    ]
    if missing:
        warnings.append(
            "Some fields are absent. Counts include optional fields. Review coverage before interpretation."
        )
    demo = family == "team_outlook" and counts["factors"]["provided"] == 0
    return dict(
        supplied_fields=counts,
        missing_groups=missing,
        warnings=warnings,
        recommended_use="demonstration_only" if demo else "review_coverage",
        **(
            {
                "style_classes": STYLE_LABELS,
                "state_uncertainty": "mass_within_six is model probability mass, not input quality or observed accuracy.",
            }
            if family == "team_outlook"
            else {}
        ),
    )


def question_report(doc):
    from models.question import prepare, instant

    require(bool(doc), "$", "at least one named case")
    spec = fields("question")
    report = {}
    warnings = []
    for i, (label, c) in enumerate(doc.items()):
        loc = f"case[{i}]"
        require(
            isinstance(c, dict)
            and isinstance(c.get("model"), str)
            and c.get("model") in spec,
            loc + ".model",
            "player, collective or minutes_forest",
        )
        if "as_of" in c:
            try:
                instant(c["as_of"])
            except (ValueError, TypeError, AttributeError):
                raise InputError(
                    loc + ".as_of", "past timestamp with timezone"
                ) from None
        if c["model"] == "minutes_forest":
            for key, lo in [("last_season", 38), ("current_season", 1)]:
                values = c.get(key)
                require(
                    isinstance(values, list) and lo <= len(values) <= 38,
                    loc + "." + key,
                    ("38" if lo == 38 else "1 to 38")
                    + " minutes entries including zeros",
                )
                for j, v in enumerate(values):
                    require(
                        type(v) in (int, float) and 0 <= v <= 150,
                        f"{loc}.{key}[{j}]",
                        "minutes from 0 to 150",
                    )
            report[f"minutes_{i}"] = dict(previous=38, current=len(c["current_season"]))
            warnings.append(
                "Minutes arrays have no timestamps. Verify match order and cutoff."
            )
            continue
        for key in ["metric", "family", "base", "season"]:
            require(key in c, loc + "." + key, "required field")
        require(
            type(c["base"]) in (int, float) and 0 < c["base"] <= 1e9,
            loc + ".base",
            "positive reference rate",
        )
        require(
            type(c.get("threshold", 1)) in (int, float)
            and 0 < c.get("threshold", 1) <= 1e9,
            loc + ".threshold",
            "positive multiplier",
        )
        require(
            c.get("direction", "higher") in ("higher", "lower", "reach", "which"),
            loc + ".direction",
            "higher, lower, reach or which",
        )
        factors = c.get("factors", {})
        require(
            isinstance(factors, dict)
            and all(
                v is None or type(v) in (int, float) and abs(v) <= 1e9
                for v in factors.values()
            ),
            loc + ".factors",
            "finite numeric fields or null",
        )
        require(
            isinstance(c["metric"], str)
            and isinstance(c["family"], str)
            and c["metric"] + "|" + c["family"] in spec[c["model"]]["eligible"],
            loc + ".metric",
            "an eligible metric and family pair",
        )
        require(
            isinstance(c["season"], list) and c["season"],
            loc + ".season",
            "earlier observations",
        )
        require(isinstance(c.get("prior", []), list), loc + ".prior", "array")
        for key in ["prior", "season"]:
            for j, row in enumerate(c.get(key, [])):
                item = f"{loc}.{key}[{j}]"
                require(isinstance(row, dict), item, "object")
                if key == "season":
                    require("minutes" in row, item + ".minutes", "minutes played")
                if key == "prior":
                    require(
                        type(row.get("year")) is int
                        and (
                            type(c.get("season_year")) is not int
                            or row["year"] < c["season_year"]
                        ),
                        item + ".year",
                        "year before season_year",
                    )
                if "played_at" in row or "available_at" in row:
                    played = timestamp(row.get("played_at"), item + ".played_at")
                    available = timestamp(
                        row.get("available_at"), item + ".available_at"
                    )
                    cutoff = (
                        instant(c["as_of"])
                        if "as_of" in c
                        else datetime.now(timezone.utc)
                    )
                    require(
                        played <= available < cutoff,
                        item + ".available_at",
                        "played_at <= available_at < as_of",
                    )
        try:
            prepare(c)
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            ArithmeticError,
        ) as exc:
            msg = (
                str(exc)
                if isinstance(exc, ValueError)
                and str(exc).startswith(
                    (
                        "Expected ",
                        "Unknown ",
                        "Invalid ",
                        "Negative ",
                        "Unsupported ",
                        "No observed",
                    )
                )
                else "valid history with minutes, dates and exposure"
            )
            raise InputError(loc, msg) from None
        for key, rows, names in [
            (
                "season",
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
            ),
            ("factors", [factors], spec[c["model"]]["factors"]),
        ]:
            possible = len(rows) * len(names)
            known = sum(r.get(k) is not None for r in rows for k in names)
            report[f"{key}_{i}"] = dict(provided=known, possible=possible)
            if known < possible:
                warnings.append(f"{loc}.{key} has missing fields")
        if any("played_at" not in r for r in c.get("prior", []) + c["season"]):
            warnings.append(loc + " lacks exact dates. Check chronology independently.")
    return dict(
        supplied_fields=report, warnings=warnings, recommended_use="review_coverage"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=FAMILIES)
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
