"""Query a prediction-only edition or explicitly refresh it from the public feed."""
import argparse
import gzip
from catalog import VERSION, STYLE_ID, STYLE_LABELS, OPTIONS, route
import time
import sys
import io
from http.client import HTTPException
from collections import Counter
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import os
import tempfile
import urllib.request

DATA = Path(__file__).resolve().parent / "data"
METRICS = json.loads((DATA / "metrics.json").read_bytes())
UNITS = {k: v["unit"] for k, v in METRICS.items()}
UNITS.update(
    state_1="points",
    state_3="points",
    style="class",
    red="%",
    yellow_zero="%",
    yellow_count="cards",
)
URL = "https://liv-ynwa.github.io/redadv/data/matchday.json"
CACHE = Path.home() / ".cache" / "reds-open" / "v1"
LIMIT = 12000000


def check(ok):
    if not ok:
        raise ValueError("Invalid or incomplete public prediction edition")


def stamp(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    check(t.tzinfo is not None and t <= datetime.now(timezone.utc))
    return t


def number(v, lo=0, hi=100):
    check(type(v) in (int, float) and lo <= v <= hi)
    return v


def text(s):
    check(isinstance(s, str) and re.fullmatch(r"[A-Za-zÀ-ž][A-Za-zÀ-ž .’'\-]{0,75}", s))
    return s


def project(raw):
    """Only construct output from typed prediction scalars. Never persist the feed."""
    check(len(raw) <= LIMIT)
    doc = json.loads(raw)
    sync = doc["sync"]
    check(sync["partial"] is False)
    stamp(sync["publishedAt"])
    rows = []
    day = doc["matchday"]
    fixture = next(f for f in day["fixtures"] if f["id"] == day["leagueId"])

    def add(f, metric, value, kind, option=1, **fields):
        when = date.fromisoformat(f["date"]).isoformat()
        rows.append(
            dict(
                date=when,
                opponent=text(f["opponent"]),
                metric=metric,
                option=option,
                prediction=value,
                kind=kind,
                **fields,
            )
        )

    for f in day["fixtures"]:
        for i, p in enumerate(f.get("score") or [], 1):
            check(
                i <= len(OPTIONS["match_score"])
                and len(p) == 2
                and all(type(n) is int and 0 <= n <= 50 for n in p)
                and type(f["home"]) is bool
            )
            add(
                f,
                "match_score",
                p,
                "preview" if f["id"] == day["leagueId"] else "archive",
                i,
                home=f["home"],
            )
    for key, spec in METRICS.items():
        if key == "match_score":
            continue
        group = doc["players"][key]
        check(group["fixtureId"] == day["leagueId"] and group["unit"] == spec["unit"])
        options = [group, *group.get("variants", [])]
        check(len(options) == spec["options"])
        for i, r in enumerate(options, 1):
            check(r["items"] and r.get("fixtureId", day["leagueId"]) == day["leagueId"])
            for current, people in [
                (True, r["items"]),
                (False, r.get("pastPlayers", [])),
            ]:
                for p in people:
                    name = text(p["name"])

                    def player_row(f, v, kind):
                        if v is not None:
                            number(v, -100 if key == "keeper_shot_value" else 0)
                        interval = {}
                        if f.get("low") is not None and f.get("high") is not None:
                            interval["interval"] = [
                                number(f[k], -100) for k in ("low", "high")
                            ]
                        add(
                            fixture if kind == "preview" else f,
                            key,
                            v,
                            kind,
                            i,
                            player=name,
                            **interval,
                        )

                    if current:
                        player_row(p, p.get("prediction"), "preview")
                    for point in p.get("earlier", []) + p.get("history", []):
                        player_row(point, point["estimate"], "archive")

    def state(f, p, k, kind):
        check(kind in ("lock", "validation", "replay", "preview", "legacy"))
        window = p["window"]
        check(len(window) == 2)
        fields = dict(interval=[number(x, -20, 120) for x in window])
        if p.get("confidence") is not None:
            fields["confidence"] = number(p["confidence"], 0, 1)
        if p.get("locked_at"):
            fields["locked_at"] = stamp(p["locked_at"]).isoformat()
        add(f, k, number(p["point"]), kind, **fields)

    for mode, k in [("single", "state_1"), ("three", "state_3")]:
        for game in doc["archive"][mode]:
            for pred in game["forecasts"]:
                state(
                    game if mode == "single" else game["matches"][0],
                    pred,
                    k,
                    pred["kind"],
                )
        for r in doc["review"][mode]:
            first = r["fixtures"][0]
            if not any(
                x["metric"] == k and x["date"] == first["date"] and x["kind"] == "lock"
                for x in rows
            ):
                state(first, r, k, "lock")
        p = doc["state"][mode]
        state(p["fixtures"][0], p, k, "preview")
    for batch in doc["archive"].get("legacy", []):
        for r in batch["rows"]:
            state(r, r, "state_1", "legacy")
    for key, kind in [("forecasts", "preview"), ("reviews", "lock")]:
        for r in doc["style"][key]:
            check(
                re.fullmatch(
                    r"(?:Higher|Lower) [a-zA-Z ]+(?:, (?:Higher|Lower) [a-zA-Z ]+){3}",
                    r["label"],
                )
            )
            check(type(r["horizon"]) is int and 1 <= r["horizon"] <= 3)
            add(
                r,
                "style",
                r["label"],
                kind,
                horizon=r["horizon"],
                confidence=number(r["confidence"], 0, 1),
            )
    cards = doc["cards"]
    check(cards["fixture"] == "vs " + fixture["opponent"])
    for r in [cards, *cards["history"]]:
        for k, field in [
            ("red", "red"),
            ("yellow_zero", "zero"),
            ("yellow_count", "expected"),
        ]:
            v = r.get(field)
            add(
                fixture if r is cards else r,
                k,
                None if v is None else number(v),
                "preview" if r is cards else "archive",
            )
    check(set(x["metric"] for x in rows) == set(UNITS))
    check(any(x["kind"] == "preview" and x["metric"] == "match_score" for x in rows))
    unique = {}
    for r in rows:
        key = tuple(
            r.get(k)
            for k in (
                "metric",
                "date",
                "opponent",
                "player",
                "option",
                "kind",
                "horizon",
            )
        )
        check(unique.setdefault(key, r) == r)
    rows = list(unique.values())
    return dict(
        source=URL,
        source_sha256=sha256(raw).hexdigest(),
        published_at=sync["publishedAt"],
        rows=sorted(rows, key=lambda x: x["date"], reverse=True),
    )


def encode(doc):
    return (
        json.dumps(
            doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )


def summary(d):
    return dict(
        published_at=d["published_at"],
        source_sha256=d["source_sha256"],
        records=len(d["rows"]),
        counts=dict(Counter(x["metric"] for x in d["rows"])),
    )


def load(edition="latest"):
    base = json.loads((DATA / "history.json").read_bytes())
    if not isinstance(edition, str):
        raise ValueError("Expected latest, bundled or a source SHA-256")
    if edition == "bundled":
        return base
    if edition != "latest" and not re.fullmatch("[a-f0-9]{64}", edition):
        raise ValueError("Expected latest, bundled or a source SHA-256")
    if edition == base["source_sha256"]:
        return base
    best = base if edition == "latest" else None
    check(not CACHE.is_symlink())
    for file in CACHE.glob("*.json"):
        check(not file.is_symlink())
        if edition != "latest" and not file.name.startswith(edition + "-"):
            continue
        check(file.is_file() and file.stat().st_size <= 2 * LIMIT)
        raw = file.read_bytes()
        doc = json.loads(raw)
        check(file.name == filename(doc, raw) and doc["source"] == URL)
        if best is None or stamp(doc["published_at"]) > stamp(best["published_at"]):
            best = doc
    if not best:
        raise ValueError("Unknown edition")
    return best


def filename(d, raw):
    check(re.fullmatch("[a-f0-9]{64}", d["source_sha256"]))
    return d["source_sha256"] + "-" + sha256(raw).hexdigest() + ".json"


def save(doc):
    latest = load()
    when = stamp(doc["published_at"])
    if when <= stamp(latest["published_at"]):
        if doc == latest:
            return "unchanged"
        raise ValueError("Stale or conflicting feed, previous edition preserved")
    raw = encode(doc)
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
        tmp.write(raw)
    os.replace(tmp.name, CACHE / filename(doc, raw))
    return "updated"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("Redirect rejected")


def fetch():
    request = urllib.request.Request(
        URL,
        headers={"Accept-Encoding": "gzip", "User-Agent": "REDS-Football/" + VERSION},
    )
    with urllib.request.build_opener(NoRedirect).open(request, timeout=90) as response:
        check(response.status == 200)
        body = response.read(LIMIT + 1)
        check(len(body) <= LIMIT)
        if int(response.headers.get("Content-Length", len(body))) != len(body):
            raise EOFError("Incomplete HTTP response")
        if response.headers.get("Content-Encoding") == "gzip":
            with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
                body = stream.read(LIMIT + 1)
        return project(body)


def update():
    for attempt in range(3):
        try:
            doc = fetch()
            break
        except (
            EOFError,
            HTTPException,
            OSError,
            json.JSONDecodeError,
            UnicodeDecodeError,
        ):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    return dict(status=save(doc), **summary(doc))


def query(
    metric,
    player="",
    opponent="",
    date_from="0001-01-01",
    date_to="9999-12-31",
    option=1,
    kind="",
    limit=25,
    offset=0,
    edition="latest",
):
    if (
        metric not in list(UNITS)
        or any(type(x) is not int for x in (limit, offset, option))
        or not 1 <= limit <= 200
        or offset < 0
        or option < 1
        or not all(
            isinstance(x, str)
            for x in [player, opponent, date_from, date_to, kind, edition]
        )
        or any(date.fromisoformat(s).isoformat() != s for s in (date_from, date_to))
        or date_from > date_to
    ):
        raise ValueError("Invalid history filters")
    d = load(edition)
    hits = [
        r
        for r in d["rows"]
        if r["metric"] == metric
        and r["option"] == option
        and player.casefold() in r.get("player", "").casefold()
        and opponent.casefold() in r["opponent"].casefold()
        and date_from <= r["date"] <= date_to
        and (not kind or r["kind"] == kind)
    ]
    metadata = {}
    if metric in OPTIONS and option <= len(OPTIONS[metric]):
        metadata["route"] = route(metric, option)
    if metric == "style":
        metadata["classes"] = STYLE_LABELS
        hits = [dict(r, style_id=STYLE_ID.get(r["prediction"])) for r in hits]
    return dict(
        **metadata,
        published_at=d["published_at"],
        source_sha256=d["source_sha256"],
        unit=UNITS[metric],
        total=len(hits),
        offset=offset,
        rows=hits[offset : offset + limit],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("metric", nargs="?", choices=list(UNITS))
    actions = cli.add_mutually_exclusive_group()
    actions.add_argument("--update", action="store_true")
    actions.add_argument(
        "--watch",
        type=int,
        metavar="MINUTES",
        help="Refresh until stopped, at least 15 minutes apart",
    )
    for key in [
        "edition",
        "player",
        "opponent",
        "date-from",
        "date-to",
        "kind",
        "option",
        "limit",
        "offset",
    ]:
        cli.add_argument(
            "--" + key,
            type=int if key in ["option", "limit", "offset"] else str,
            default=argparse.SUPPRESS,
        )
    a = vars(cli.parse_args())
    interval = a.pop("watch")
    if interval is not None:
        if interval < 15 or a["metric"]:
            cli.error("Use --watch with at least 15 minutes and no metric")
        try:
            while True:
                try:
                    print(json.dumps(update()), flush=True)
                except (
                    HTTPException,
                    EOFError,
                    ValueError,
                    KeyError,
                    TypeError,
                    StopIteration,
                    OSError,
                    AttributeError,
                    IndexError,
                ) as e:
                    print(
                        f"Refresh failed ({type(e).__name__}), previous edition preserved",
                        file=sys.stderr,
                    )
                time.sleep(interval * 60)
        except KeyboardInterrupt:
            raise SystemExit(0)
    try:
        if a.pop("update"):
            outcome = update()
            if not a["metric"]:
                print(json.dumps(outcome, indent=2))
                raise SystemExit(0)
        print(
            json.dumps(
                query(**a)
                if a["metric"]
                else summary(load(a.get("edition", "latest"))),
                indent=2,
                ensure_ascii=False,
            )
        )
    except (
        EOFError,
        HTTPException,
        ValueError,
        KeyError,
        TypeError,
        StopIteration,
        OSError,
        AttributeError,
        IndexError,
    ) as exc:
        cli.error(f"Cannot load predictions ({exc}). Bundled files remain unchanged.")
