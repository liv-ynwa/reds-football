"""Fit the reference networks in memory from a small pre-match JSON contract."""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import torch
from torch.nn import functional as F
from .networks import AUX, PerformanceGoals, SearchEventNet, measured_loss

PERSON = (
    "goals",
    "assists",
    "started",
    "appeared",
    "minutes",
    "shots",
    "sot",
    "key_passes",
    "xg",
    "box_touches",
    "crosses",
    "aerial_won",
    "aerial_total",
    "days_ago",
)
TEAM = (
    "home",
    "gf",
    "ga",
    "shots",
    "opp_shots",
    "sot",
    "opp_sot",
    "xg",
    "opp_xg",
    "setpiece",
    "opp_setpiece",
    "days_ago",
)
TARGETS = (
    "scores",
    "assist",
    "key_passes",
    "clearance_blocks",
    "tackles",
    "keeper_shot_value",
)
GROUPS = dict.fromkeys(("I", "P1", "P2", "P3", "P4", "P5", "T", "O", "D"), True)


def instant(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if t.utcoffset() is None:
        raise ValueError("Specify the time zone")
    return t


def number(x):
    if x is None:
        return float("nan")
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("Use a number or null")
    return float(x)


def values(row, names):
    if set(row) != set(names):
        raise ValueError(f"Expected fields {names}")
    return [number(row[k]) for k in names]


def history(rows, key, names):
    width = max(1, max(len(row[key]) for row in rows))
    x = torch.full((len(rows), width, len(names)), float("nan"))
    mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for i, row in enumerate(rows):
        cutoff = instant(row["kickoff"])
        previous = None
        for j, r in enumerate(row[key]):
            date = instant(r["played_at"])
            if not date <= instant(r["available_at"]) < cutoff or (
                previous and date <= previous
            ):
                raise ValueError("History out of order or unavailable before kickoff")
            previous = date
            x[i, j] = torch.tensor(
                values(r["stats"], names[:-1])
                + [(cutoff - date).total_seconds() / 86400]
            )
            mask[i, j] = True
    return x, mask


def encode(x, mask, training):
    # Fit on observed historical steps belonging to training cases only.
    t = x[mask & training[:, None]]
    if not len(t):
        raise ValueError("Missing training history")
    missing = x.isnan()
    med = t.nanmedian(0).values.nan_to_num()
    t = torch.where(t.isnan(), med, t)
    std = t.std(0, unbiased=False)
    z = (torch.where(missing, med, x) - t.mean(0)) / std.clamp_min(1e-6)
    z[..., std < 1e-6] = 0
    return torch.cat([z, missing.float()], -1).masked_fill(~mask.unsqueeze(-1), 0)


def train(model, objective, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = objective()
        if not loss.isfinite():
            raise ValueError("Invalid loss")
        loss.backward()
        optimizer.step()
    model.eval()


def fit_predict(doc, epochs=3):
    torch.manual_seed(41)
    torch.set_num_threads(1)
    rows = doc["training"] + [doc["forecast"]]
    n = len(rows) - 1
    if n < 2 or epochs < 1 or "labels" in rows[-1]:
        raise ValueError("Need training cases and one unlabeled forecast")
    cutoff = instant(rows[-1]["kickoff"])
    for r in rows:
        if type(r["home"]) is not bool:
            raise ValueError("home must be boolean")
    for r in rows[:-1]:
        if not instant(r["kickoff"]) < instant(r["labels_available_at"]) < cutoff:
            raise ValueError("Future training labels")
    player, pm = history(rows, "player", PERSON)
    sides = [r | {"side": r[k]} for k in ("own", "opponent") for r in rows]
    team, tm = history(sides, "side", TEAM)
    # Fit the transform jointly on the training perspectives of both teams.
    m = len(rows)
    indices = torch.arange(2 * m)
    z = encode(team, tm, indices % m != n)
    p = encode(player, pm, torch.arange(m) < n)
    home = torch.tensor([r["home"] for r in rows], dtype=torch.float)
    args = [p, pm, player[:, :, -1].nan_to_num()]
    for sl in (slice(0, m), slice(m, None)):
        args.extend([z[sl], tm[sl], team[sl, :, -1].nan_to_num()])
    args.extend([home[:, None], torch.zeros(m, dtype=torch.long)])
    result = {}
    for target in TARGETS:
        label = torch.tensor([number(r["labels"][target]) for r in rows[:-1]])
        valid = label.isfinite()
        if not valid.any():
            result[target] = None
            continue
        y = label[valid]
        binary = target in ("scores", "assist")
        if binary and not ((y == 0) | (y == 1)).all():
            raise ValueError("Binary labels must be 0 or 1")
        if (
            not binary
            and target != "keeper_shot_value"
            and not ((y >= 0) & (y == y.floor())).all()
        ):
            raise ValueError("Counts must be nonnegative integers")
        net = SearchEventNet(p.size(-1), z.size(-1), 1, 0, GROUPS)

        def convert(v):
            if binary:
                return v.sigmoid() * 100
            return v if target == "keeper_shot_value" else F.softplus(v)

        def objective():
            v = net(*[x[:n][valid] for x in args])
            return (
                F.binary_cross_entropy_with_logits(v, y)
                if binary
                else F.mse_loss(convert(v), y)
            )

        train(net, objective, epochs)
        with torch.no_grad():
            result[target] = float(convert(net(*[x[n:] for x in args]))[0])
    # This reduced example has team histories only. The roster branch is masked.
    aux = torch.tensor(
        [values(r["labels"][k], AUX) for k in ("own_aux", "opp_aux") for r in rows[:-1]]
    )
    goals = torch.tensor(
        [number(r["labels"]["score"][j]) for j in (0, 1) for r in rows[:-1]]
    )
    if (
        not goals.isfinite().all()
        or not ((goals >= 0) & (goals == goals.floor())).all()
        or (aux < 0).any()
    ):
        raise ValueError("Invalid team targets")
    mean = aux.nanmean(0).nan_to_num().clamp_min(0.01)
    std = (aux - mean).square().nanmean(0).sqrt().nan_to_num().clamp_min(1.0)
    model = PerformanceGoals(
        dict(
            players={"features": 1},
            team={"features": len(TEAM)},
            mean=mean.tolist(),
            std=std.tolist(),
        )
    )
    features = (
        z,
        tm,
        torch.zeros_like(tm, dtype=torch.long),
        torch.zeros(1, 1, 2),
        torch.zeros(1, 1, dtype=torch.bool),
        torch.cat([home, 1 - home]),
        (indices + m) % (2 * m),
    )

    def score_loss():
        pred, numeric = model(features, indices[indices % m != n])
        return F.mse_loss(pred, goals) + measured_loss(numeric, aux, model.scale)

    train(model, score_loss, epochs)
    with torch.no_grad():
        result["match_score"] = model(features, torch.tensor([n, n + m]))[0].tolist()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "file",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1] / "examples/synthetic.json",
    )
    cli.add_argument("--epochs", type=int, default=3)
    args = cli.parse_args()
    print(
        json.dumps(
            {
                "mode": "reference fit only",
                "forecast": fit_predict(json.loads(args.file.read_text()), args.epochs),
            },
            indent=2,
            allow_nan=False,
        )
    )
