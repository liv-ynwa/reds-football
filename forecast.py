"""Build all match and player views from one selected projection."""

import argparse
import history
from catalog import route as route_info, routes
import json
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parent / "data" / "forecasts.json"
DATA = json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def view(edition="latest"):
    if edition == "legacy":
        return DATA
    doc = history.load(edition)
    scores = {}
    players = {k: {} for k in history.METRICS if k != "match_score"}
    featured = set()
    participants = set()
    for r in doc["rows"]:
        k = r["metric"]
        key = (r["date"], r["opponent"])
        if k == "match_score":
            entry = scores.setdefault(
                key, dict(date=key[0], opponent=key[1], home=r["home"], score={})
            )
            if r["kind"] == "preview":
                featured.add(key)
            history.check(
                entry["home"] == r["home"] and r["option"] not in entry["score"]
            )
            entry["score"][r["option"]] = r["prediction"]
        elif k in players and r["kind"] == "preview":
            participants.add(key)
            players[k].setdefault(r["option"], []).append(
                dict(name=r["player"], prediction=r["prediction"])
            )
    history.check(len(featured) == 1 and participants == featured)
    for entry in scores.values():
        picks = entry["score"]
        history.check(
            sorted(picks) == list(range(1, len(picks) + 1)) and 1 <= len(picks) <= 2
        )
        entry["score"] = [picks[n] for n in sorted(picks)]
    history.check(
        all(
            sorted(g) == list(range(1, history.METRICS[k]["options"] + 1))
            for k, g in players.items()
        )
    )
    return dict(
        published_at=doc["published_at"],
        source=doc["source"],
        source_sha256=doc["source_sha256"],
        fixture=scores[next(iter(featured))],
        score_archive=[scores[key] for key in sorted(scores, reverse=True)],
        players={
            k: dict(
                unit=history.UNITS[k],
                routes=[dict(option=i, values=g[i]) for i in sorted(g)],
            )
            for k, g in players.items()
        },
    )


def provenance(data):
    return {
        k: data[k]
        for k in ("source", "published_at", "source_sha256", "source_blob")
        if k in data
    }


def edition_info(edition="latest"):
    data = view(edition)
    f = data["fixture"]
    available = {
        "match_score": list(range(1, len(f["score"]) + 1)),
        **{k: [r["option"] for r in g["routes"]] for k, g in data["players"].items()},
    }
    return dict(
        **provenance(data),
        fixture=f,
        options={k: len(v) for k, v in available.items()},
        routes={
            k: [dict(r, available=r["option"] in ids) for r in routes(k)]
            for k, ids in available.items()
        },
    )


def list_scores(edition="latest"):
    data = view(edition)
    return dict(
        **provenance(data),
        team_order="Liverpool first",
        forecasts=data["score_archive"],
    )


def lookup(metric="match_score", option=1, player="", edition="latest"):
    data = view(edition)
    f = data["fixture"]
    output = dict(
        **provenance(data),
        route=route_info(metric, option),
        metric=metric,
        opponent=f["opponent"],
        date=f["date"],
        home=f["home"],
        option=option,
    )
    if type(option) is not int or option < 1 or not isinstance(player, str):
        raise ValueError("Expected a positive integer option and a text player filter")
    if metric == "match_score":
        if player or option > len(f["score"]):
            raise ValueError("Score option unavailable or unexpected player")
        output.update(
            unit="goals",
            teams=["Liverpool", f["opponent"]],
            values=f["score"][option - 1],
        )
    else:
        if metric not in data["players"]:
            raise ValueError("Unknown metric")
        group = data["players"][metric]
        route = next((r for r in group["routes"] if r["option"] == option), None)
        if not route:
            raise ValueError("Forecast option unavailable")
        output.update(
            unit=group["unit"],
            values=[
                p for p in route["values"] if player.casefold() in p["name"].casefold()
            ],
        )
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "metric",
        nargs="?",
        default="match_score",
        choices=["match_score", *DATA["players"]],
    )
    cli.add_argument("--edition", default="latest")
    cli.add_argument("--player", default="")
    cli.add_argument("--option", type=int, default=1)
    try:
        print(
            json.dumps(lookup(**vars(cli.parse_args())), ensure_ascii=False, indent=2)
        )
    except ValueError as exc:
        cli.error(str(exc))
