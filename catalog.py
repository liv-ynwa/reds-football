"""Stable public vocabulary for the v1 forecast series."""
VERSION = "1.1.0"
FAMILIES = {
    "team_outlook": "Team Outlook",
    "redadv": "Player and Score Forecasts",
    "question": "Football Questions",
}
STYLES = [
    (
        "low_cards",
        "fewer cards",
        "Lower cards, Lower opposition cards, Lower bookings, Lower opposition bookings",
    ),
    (
        "own_attack",
        "higher own attacking volume",
        "Higher xG, Higher shots, Higher dangerous attacks, Lower opposition possession",
    ),
    (
        "opponent_attack",
        "higher opposing attacking volume",
        "Higher activity, Higher opposition shots, Higher opposition dangerous attacks, Higher opposition possession",
    ),
    (
        "high_cards",
        "more cards",
        "Higher bookings, Higher opposition bookings, Higher cards, Higher opposition cards",
    ),
]
STYLE_LABELS = [dict(id=k, short=s, archive=a) for k, s, a in STYLES]
STYLE_ID = {v: k for k, s, a in STYLES for v in (s, a)}
FEATURE = "Full-feature"
RECURRENT = "Recurrent adapter"
CONTROL = "Independent control"
RELIABILITY = "Reliability-selected"
BASE = [FEATURE, RECURRENT, CONTROL, RELIABILITY]
DEFENCE = [f"{kind} / {method}" for kind in ("Base", "Extended") for method in BASE]
OPTIONS = {
    "scores": ["Calibrated full-feature ensemble", RECURRENT, CONTROL, RELIABILITY],
    "assist": ["Calibrated full-feature ensemble", CONTROL, RELIABILITY],
    "key_passes": [*DEFENCE[4:], DEFENCE[0]],
    "clearance_blocks": DEFENCE,
    "tackles": DEFENCE,
    "keeper_shot_value": [
        RELIABILITY,
        FEATURE,
        RECURRENT,
        CONTROL,
        "Joint goalkeeper network",
    ],
    "match_score": ["Primary score selection", "Alternative score selection"],
}


def route(metric, option):
    if metric not in OPTIONS:
        raise ValueError("Unknown option metric")
    names = OPTIONS[metric]
    if type(option) is not int or not 1 <= option <= len(names):
        raise ValueError("Unknown option for this metric")
    return dict(
        metric=metric,
        option=option,
        name=names[option - 1],
        kind="score_selection" if metric == "match_score" else "player_model",
        offline_weights=option == 1,
    )


def routes(metric):
    return [route(metric, i + 1) for i in range(len(OPTIONS[metric]))]
