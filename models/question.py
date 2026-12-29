"""Structured comparisons and season minutes with the three Question forests."""

from datetime import datetime, timezone
from math import isfinite, log, log1p
from .forest import config, proba


def finite(x):
    if type(x) not in (float, int) or not isfinite(x) or abs(x) > 1e9:
        raise ValueError("Expected finite input")
    return float(x)


def minutes(case):
    last = case["last_season"]
    current = case["current_season"]
    if (
        not isinstance(last, list)
        or not isinstance(current, list)
        or len(last) != 38
        or not 0 < len(current) <= 38
        or any(not 0 <= finite(m) <= 150 for m in last + current)
    ):
        raise ValueError(
            "Expected 38 last-season and 1–38 current-season minutes, including zeros"
        )
    seq = (last + current)[-15:]
    prev = sum(last)
    played = sum(current)
    k = len(current)
    values = [
        log((played + sum(seq) / len(seq) * (38 - k) + 1) / (prev + 1)),
        log((played * 38 / k + 1) / (prev + 1)),
        log1p(prev),
        played / (90 * k),
    ]
    p = proba("minutes_forest", config("question")["minutes_forest"], values)[1]
    return {
        "probability_exceed_last_season": p,
        "verdict": "yes" if p >= 0.7 else "no" if p <= 1 - 0.7 else "uncertain",
    }


def instant(value):
    if not isinstance(value, str):
        raise ValueError("Expected ISO timestamp")
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None or t > datetime.now(timezone.utc):
        raise ValueError("Expected a past, timezone-aware timestamp")
    return t


def check_history(case, season, prior):
    cutoff = instant(case["as_of"]) if "as_of" in case else datetime.now(timezone.utc)
    year = case.get("season_year", cutoff.year - int(cutoff.month < 7))
    if (
        type(year) is not int
        or not 1800 <= year <= cutoff.year
        or cutoff.year - year > 1
    ):
        raise ValueError("Expected current season start year at as_of")
    if not isinstance(season, list) or not season or not isinstance(prior, list):
        raise ValueError("Expected season and prior arrays")
    previous = 0
    last = None
    for rows, is_prior in [(prior, True), (season, False)]:
        for r in rows:
            if not isinstance(r, dict):
                raise ValueError("Expected a history object")
            y = r.get("year", None if is_prior else year)
            if (
                type(y) is not int
                or y < max(1800, previous)
                or (y >= year if is_prior else y != year)
            ):
                raise ValueError(
                    "Expected earlier prior years and current season rows in order"
                )
            previous = y
            if "played_at" in r or "available_at" in r:
                played = instant(r.get("played_at"))
                if (
                    not played <= instant(r.get("available_at")) < cutoff
                    or (last and played <= last)
                    or played.year not in (y, y + 1)
                ):
                    raise ValueError("History is out of order or unavailable at as_of")
                last = played
            if "minutes" in r and finite(r["minutes"]) < 0:
                raise ValueError("Negative minutes")
            for key in ["home", "league", "starter"]:
                if r.get(key) is not None and finite(r[key]) not in (0, 1):
                    raise ValueError("Expected a numeric flag")
            if (
                r.get("possession") is not None
                and not 0 <= finite(r["possession"]) <= 100
            ):
                raise ValueError("Invalid possession")


def prepare(case):
    name = case["model"]
    if name not in ("player", "collective"):
        raise ValueError("Unknown Question model")
    spec = config("question")[name]
    metric = case["metric"]
    family = case["family"]
    if (
        f"{metric}|{family}" not in spec["eligible"]
        or spec["lines"].get(family) is None
    ):
        raise ValueError("Unsupported metric and family")
    base = finite(case["base"])
    if base <= 0:
        raise ValueError("Positive reference rate required")
    season = case["season"]
    prior = case.get("prior", [])
    check_history(case, season, prior)

    def aggregate(rows):
        y = e = 0.0
        for r in rows:
            if r.get("events") is None or r.get("exposure") is None:
                continue
            if finite(r["events"]) < 0 or finite(r["exposure"]) < 0:
                raise ValueError("Negative event or exposure")
            if r["exposure"] > 0:
                y += r["events"]
                e += r["exposure"]
        return y, e

    def level(rows):
        y, e = aggregate(rows)
        return log((y + 0.5) / (base * e + 0.5)) if e > 0 else None

    def mean(key):
        v = [finite(r[key]) for r in season if r.get(key) is not None]
        return sum(v) / len(v) if v else None

    last = (
        [r for r in prior if r["year"] == max(x["year"] for x in prior)]
        if prior
        else []
    )
    sy, se = aggregate(season)
    py, pe = aggregate(prior)
    if se <= 0:
        raise ValueError("No observed exposure")
    x = dict(
        metric=spec["metrics"].index(metric),
        family=spec["families"].index(family),
        rate_kind=int(metric in spec["rates"]),
        matches=len(season),
        z_all=level(prior + season),
        z_season=level(season),
        season_events=sy,
        season_exposure=se,
        z_last=level(last),
        last_exposure=aggregate(last)[1],
        z_prior=level(prior),
        prior_events=py,
        prior_exposure=pe,
        prior_matches=len(prior),
        z_recent=level(season[-5:]),
        season_minutes=sum(finite(r["minutes"]) for r in season),
        starts=mean("starter"),
        league_share=mean("league"),
        home_share=mean("home"),
        opponent_rank=mean("opponent_rank"),
        possession=mean("possession"),
        log_base=log(base),
    )
    factors = case.get("factors", {})
    if set(factors) - set(spec["features"][28:]):
        raise ValueError("Unknown context factor")
    x.update(factors)
    return spec, x


def predict(case):
    if not isinstance(case, dict):
        raise ValueError("Expected a Question case")
    if "as_of" in case and case.get("model") == "minutes_forest":
        instant(case["as_of"])
    if case["model"] == "minutes_forest":
        return minutes(case)
    spec, x = prepare(case)
    cut = finite(case.get("threshold", 1))
    direction = case.get("direction", "higher")
    if cut <= 0 or direction not in ("higher", "lower", "reach", "which"):
        raise ValueError("Invalid comparison")
    lo, hi = spec["cuts"]

    def above(level):
        row = dict(x, log_cut=log(min(hi, max(lo, level))))
        for suffix in ["all", "season", "last", "prior", "recent"]:
            value = row["z_" + suffix]
            row["gap_" + suffix] = value - row["log_cut"] if value is not None else None
        values = [
            finite(row[key]) if row.get(key) is not None else fill
            for key, fill in zip(spec["features"], spec["medians"])
        ]
        return min(0.99, max(0.01, proba(case["model"], spec, values)[1]))

    goal = cut * (0.9 if direction == "reach" else 1.0)
    p = above(goal)
    if direction == "lower":
        p = 1.0 - p
    line = spec["lines"][case["family"]]
    decided = max(p, 1 - p) >= line
    equal = (
        direction != "reach"
        and not decided
        and above(cut * 0.9) >= line
        and above(cut * (1 / 0.9)) <= 1 - line
    )
    return dict(
        probability=p,
        confidence=max(p, 1 - p),
        threshold_clipped=not lo <= goal <= hi,
        verdict=("yes" if p >= 0.5 else "no")
        if decided
        else "similar"
        if equal
        else "uncertain",
    )
