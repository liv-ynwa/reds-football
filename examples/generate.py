"""All numbers below are fictional. Generate a self-contained contract example."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path


def date(i):
    return (datetime(2001, 1, 1, tzinfo=timezone.utc) + timedelta(days=i)).isoformat()


def prior(i, kind):
    if kind == "player":
        stats = dict(
            goals=i % 2,
            assists=0,
            started=1,
            appeared=1,
            minutes=90,
            shots=2,
            sot=1,
            key_passes=i % 3,
            xg=0.25,
            box_touches=3,
            crosses=None,
            aerial_won=1,
            aerial_total=2,
        )
    else:
        stats = dict(
            home=int(kind == "own"),
            gf=i % 3,
            ga=1,
            shots=11,
            opp_shots=9,
            sot=4,
            opp_sot=3,
            xg=1.1,
            opp_xg=1.0,
            setpiece=3,
            opp_setpiece=2,
        )
    return dict(played_at=date(i), available_at=date(i + 1), stats=stats)


def aux(i):
    return dict(
        shots=10 + i,
        sot=4,
        xg=1.2,
        passes=400,
        assists=i % 2,
        yellow_cards=1,
        red_cards=0,
        interceptions=8,
        tackles=13,
        corners=3,
        possession=50,
        fouls=9,
    )


def case(i):
    j = i * 7
    row = dict(kickoff=date(j), home=bool(i % 2))
    for kind in ("own", "opponent", "player"):
        row[kind] = [prior(j - 7, kind), prior(j - 3, kind)]
    if i < 5:
        row.update(
            labels_available_at=date(j + 1),
            labels=dict(
                scores=i % 2,
                assist=int(i == 2),
                key_passes=i,
                clearance_blocks=2,
                tackles=i % 3,
                keeper_shot_value=[None, None, -0.4, 0.2][i - 1],
                score=[1 + i % 2, 1],
                own_aux=aux(i),
                opp_aux=aux(i + 1),
            ),
        )
    return row


if __name__ == "__main__":
    Path(__file__).with_name("synthetic.json").write_text(
        json.dumps(
            dict(training=[case(i) for i in range(1, 5)], forecast=case(5)), indent=2
        )
        + "\n"
    )
