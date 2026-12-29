"""Read only the bundled, dated public edition."""

import argparse
import json
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parent / "data" / "forecasts.json"
DATA = json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def lookup(metric="match_score", option=1, player=""):
    f = DATA["fixture"]
    output = dict(
        published_at=DATA["published_at"],
        source=DATA["source"],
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
        if metric not in DATA["players"]:
            raise ValueError("Unknown metric")
        group = DATA["players"][metric]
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
    cli.add_argument("--player", default="")
    cli.add_argument("--option", type=int, default=1)
    try:
        print(
            json.dumps(lookup(**vars(cli.parse_args())), ensure_ascii=False, indent=2)
        )
    except ValueError as exc:
        cli.error(str(exc))
