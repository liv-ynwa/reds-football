"""CPU inference with public numeric weights and pre-match JSON. No fitting."""

import hashlib
import json
import math
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from .networks import AutonomousNet, PerformanceGoals, SearchEventNet

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ("key_passes", "clearance_blocks", "tackles")
KEEPER = "keeper_shot_value"
PLAYER_TARGETS = ("scores", "assist", *COUNTS, KEEPER)


def read_verified(name):
    manifest = dict(
        line.split("  ", 1)[::-1]
        for line in (ROOT / "SHA256SUMS").read_text().splitlines()
    )
    data = (ROOT / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest.get(name):
        raise ValueError(f"Bundle integrity check failed for {name}")
    return json.loads(data)


@lru_cache(maxsize=1)
def fields():
    return read_verified("models/inputs.json")


@lru_cache(maxsize=7)
def load(target):
    if target not in (*PLAYER_TARGETS, "match_score"):
        raise ValueError("Unknown target")
    spec = read_verified(f"weights/{target}.json")
    if spec["target"] != target or len(spec["members"]) != (
        3 if target in ("scores", "assist") else 1
    ):
        raise ValueError("Inconsistent weights")
    models = []
    width = {k: len(v["means"]) for k, v in spec["stats"].items()}
    for raw in spec.pop("members"):
        if target == "match_score":
            net = PerformanceGoals(
                dict(
                    team={"features": width["team"]},
                    players={"features": width["players"]},
                    mean=raw["mean"],
                    std=raw["scale"],
                )
            )
        else:
            dims = (
                width["player"] * 2,
                width["team"] * 2,
                width["context"] * 2,
                len(raw["identity.weight"]) - 1,
            )
            if target == KEEPER:
                config = dict(
                    spec["gates"],
                    architecture="direct",
                    deviation=False,
                    hidden=spec["hidden"],
                    dropout=0.0,
                    identity_dropout=0.0,
                )
                net = AutonomousNet(*dims, config)
            else:
                net = SearchEventNet(*dims, spec["gates"])
        net.load_state_dict(
            {k: torch.tensor(v, dtype=torch.float32) for k, v in raw.items()},
            strict=True,
        )
        models.append(net.eval())
    return spec, models


def number(v):
    if v is None:
        return math.nan
    if type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e9:
        raise ValueError("Use finite numeric features or null")
    return float(v)


def vector(obj, names):
    return [number(obj.get(k)) for k in names]


def keys(obj, allowed, required=()):
    if not isinstance(obj, dict) or set(obj) - set(allowed) or set(required) - set(obj):
        raise ValueError(f"Unexpected or missing fields. Allowed: {allowed}")


def time(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if t.utcoffset() is None:
        raise ValueError("Time zone required")
    return t.astimezone(timezone.utc)


def sequence(items, cutoff, player=False):
    if not isinstance(items, list) or not items:
        raise ValueError("Provide prior observations")
    prev = None
    allowed = (
        fields()["person"] + fields()["keeper"] + list(COUNTS[1:])
        if player
        else fields()["team"] + fields()["score_team"]
    )
    result = []
    for item in items:
        required = ("played_at", "available_at", "stats")
        keys(item, [*required, *(() if player else ("roster",))], required)
        date = time(item["played_at"])
        if not date <= time(item["available_at"]) < cutoff or (
            prev is not None and date <= prev
        ):
            raise ValueError("History must be chronological and available before as_of")
        prev = date
        stats = item["stats"]
        keys(stats, allowed)
        if not any(math.isfinite(number(v)) for v in stats.values()):
            raise ValueError("Empty stats")
        roster = item.get("roster", [])
        if not isinstance(roster, list):
            raise ValueError("Invalid roster")
        for r in roster:
            keys(r, fields()["score_roster"])
        result.append((date, stats, roster))
    return result


def normalize(x, stats, mask=None):
    # Use float64 for the saved train-only transformation, then float32 for inference.
    x = x.double()
    missing = x.isnan()

    def col(k):
        return torch.tensor(stats[k], dtype=torch.float64)

    observed = torch.where(missing, col("medians"), x)
    z = (observed - col("means")) / col("scales")
    out = torch.cat(
        [z * col("active_values"), missing * col("active_missing")], -1
    ).float()
    if mask is not None:
        out = out.masked_fill(~mask[..., None], 0)
    if not out.isfinite().all():
        raise ValueError("Invalid transformed input")
    return out


def stream(history, cutoff, target, spec, personal):
    names = list(fields()["person" if personal else "team"])
    if personal and target not in ("scores", "assist"):
        names += fields()["keeper"]
        if target in COUNTS:
            names += [target]
    x = torch.full((1, 30, len(names) + 1), math.nan)
    mask = torch.zeros((1, 30), dtype=torch.bool)
    for i, (date, row, _) in enumerate(history[-30:], 30 - min(30, len(history))):
        days = (cutoff - date).total_seconds() / 86400
        if i < 30 - spec["window"] or (spec["family"] != "event" and days < 3):
            continue
        values = vector(row, names)
        if personal and target in COUNTS and days <= 3:
            values[-1] = math.nan
        if not personal:
            if values[3:5] == [0, 0]:
                values[3:7] = [math.nan] * 4
            if values[7:9] == [0, 0]:
                values[7:9] = [math.nan] * 2
        mask[0, i] = True
        x[0, i] = torch.tensor(values + [days])
    name = "player" if personal else "team"
    return normalize(x, spec["stats"][name], mask), mask, x[:, :, -1].nan_to_num()


def player_prediction(target, person, history, sides, doc, cutoff):
    role = person["role"]
    if (target == KEEPER and role != "G") or (target in COUNTS[1:] and role == "G"):
        return None
    spec, nets = load(target)
    args = []
    for i, seq in enumerate([history, *sides]):
        args.extend(stream(seq, cutoff, target, spec, i == 0))
    opp = vector(doc.get("opponent_context", {}), fields()["opponent_context"])
    if spec["family"] != "event" and opp[8] < 3:
        opp = [math.nan] * 10
    ctx = [float(doc["home"]), *opp, *[float(role == r) for r in "GDMFU"]]
    if target == "key_passes":
        ctx += vector(person.get("creation", {}), fields()["creation"])
    args.append(normalize(torch.tensor([ctx]), spec["stats"]["context"]))
    slot = person.get("slots", {}).get(target, 0)
    if type(slot) is not int or not 0 <= slot < nets[0].identity.num_embeddings:
        raise ValueError("Invalid anonymous slot")
    args.append(torch.tensor([slot], dtype=torch.long))
    z = torch.stack([net(*args) for net in nets]).mean()
    if spec["family"] == "event":
        cal = spec["calibration"]
        return float(
            (z.double() * cal["scale"] + cal["bias"]).clamp(-40, 40).sigmoid() * 100
        )
    if target == KEEPER:
        return float(z * spec["scale"] + spec["center"])
    return float(F.softplus(z))


def score_inputs(sides, kickoff, home, window):
    seq = torch.full((2, window, len(fields()["score_team"]) + 1), math.nan)
    mask = torch.zeros((2, window), dtype=torch.bool)
    history = torch.zeros((2, window), dtype=torch.long)
    records = [[]]
    for i, games in enumerate(sides):
        for j, (date, row, roster) in enumerate(
            games[-window:], window - min(window, len(games))
        ):
            days = (kickoff.date() - date.date()).days
            if days <= 0:
                raise ValueError("Score histories must precede the fixture day")
            seq[i, j] = torch.tensor(vector(row, fields()["score_team"]) + [days])
            mask[i, j] = True
            history[i, j] = len(records)
            records.append(roster)
    width = max(1, max(map(len, records)))
    people = torch.full((len(records), width, len(fields()["score_roster"])), math.nan)
    present = torch.zeros((len(records), width), dtype=torch.bool)
    for r, roster in enumerate(records):
        for j, row in enumerate(roster):
            people[r, j] = torch.tensor(vector(row, fields()["score_roster"]))
            present[r, j] = True
    return (
        seq,
        mask,
        history,
        people,
        present,
        torch.tensor([float(home), float(not home)]),
        torch.tensor([1, 0]),
    )


def score_prediction(sides, kickoff, home):
    spec, (model,) = load("match_score")
    seq, mask, history, people, present, venue, reverse = score_inputs(
        sides, kickoff, home, spec["window"]
    )
    stats = spec["stats"]
    features = (
        normalize(seq, stats["team"], mask),
        mask,
        history,
        normalize(people, stats["players"], present),
        present,
        venue,
        reverse,
    )
    goals, _ = model(features, torch.arange(2))
    return dict(
        order=["own", "opponent"],
        estimates=goals.tolist(),
        pick=[math.floor(x + 0.5) for x in goals.tolist()],
    )


@torch.inference_mode()
def predict(doc):
    required = ["as_of", "kickoff", "home", "own", "opponent"]
    keys(doc, [*required, "opponent_context", "players"], required)
    as_of = time(doc["as_of"])
    kickoff = time(doc["kickoff"])
    if as_of >= kickoff or type(doc["home"]) is not bool:
        raise ValueError("Invalid forecast time or venue")
    keys(doc.get("opponent_context", {}), fields()["opponent_context"])
    sides = [sequence(doc[k], as_of) for k in ("own", "opponent")]
    output = {
        "match_score": score_prediction(sides, kickoff, doc["home"]),
        "players": [],
    }
    if not isinstance(doc.get("players", []), list):
        raise ValueError("Expected a player list")
    for person in doc.get("players", []):
        keys(
            person,
            ("name", "role", "history", "creation", "slots"),
            ("name", "role", "history"),
        )
        if person["role"] not in tuple("GDMFU") or not isinstance(person["name"], str):
            raise ValueError("Invalid display name or role")
        keys(person.get("creation", {}), fields()["creation"])
        keys(person.get("slots", {}), PLAYER_TARGETS)
        history = sequence(person["history"], as_of, True)
        values = {
            t: player_prediction(t, person, history, sides, doc, as_of)
            for t in PLAYER_TARGETS
        }
        output["players"].append(dict(name=person["name"], **values))
    json.dumps(output, allow_nan=False)
    return output
