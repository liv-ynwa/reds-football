"""Six Team Outlook models, using only supplied pre-match observations."""

from types import SimpleNamespace
import warnings
import numpy as np
import torch
from .forest import config, proba
from .pretrained import time, keys, vector
from .team_outlook_networks import (
    STATS,
    SEGMENTS,
    Scaler,
    Inputs,
    ThreeMatchSequence,
    EventGRU,
    tolerance_center,
)


def array(rows, names, precision=np.float32):
    for r in rows:
        keys(r, names)
    return np.array([vector(r, names) for r in rows], dtype=precision)


def ew(rows, name, h):
    values = [r["stats"][name] for r in rows if r["stats"].get(name) is not None]
    return (
        np.average(values, weights=0.5 ** (np.arange(len(values))[::-1] / h))
        if values
        else np.nan
    )


def assemble(doc):
    fields = ["as_of", "fixtures", "histories"]
    keys(doc, fields + ["extra", "context", "factors", "previous_totals"], fields)
    origin = time(doc["as_of"])
    fixtures = doc["fixtures"]
    if len(fixtures) != 3 or len(doc["histories"]) != 4:
        raise ValueError("Supply three fixtures and four team streams")
    dates = [time(f["kickoff"]) for f in fixtures]
    if not origin < dates[0] < dates[1] < dates[2] or not all(
        type(f["home"]) is bool for f in fixtures
    ):
        raise ValueError("Invalid schedule")
    state = config("state_3")
    style = config("style")
    allrows = []
    indices = np.full((1, 4, 20), -1, dtype=np.int64)
    ctx = {}
    for side, rows in enumerate(doc["histories"]):
        if not rows:
            raise ValueError("Each team needs earlier games")
        prefix = "own_" if side == 0 else f"opp{side}_"
        prev = None
        for r in rows:
            keys(
                r,
                [
                    "date",
                    "available_at",
                    "stats",
                    "segments",
                    "style",
                    "base_possession",
                ],
                ["date", "available_at", "stats"],
            )
            d = time(r["date"])
            if (
                not d <= time(r["available_at"]) < origin
                or d.date() >= dates[0].date()
                or (prev and prev >= d)
            ):
                raise ValueError("Non-chronological or unavailable history")
            prev = d
            keys(r["stats"], state["stats"])
            if not r["stats"]:
                raise ValueError("Missing team observations")
            if len(r.get("segments", [{}] * 6)) != 6:
                raise ValueError("Expected six segments")
        for key in state["context"]:
            if key.startswith(prefix + "ew"):
                h, name = key[len(prefix) + 2 :].split("_", 1)
                ctx[key] = ew(rows, name, int(h))
        if side == 0:
            ctx["own_days_since_last"] = (dates[0].date() - prev.date()).days
        else:
            ctx[prefix + "home"] = int(fixtures[side - 1]["home"])
        group = rows[-20:]
        indices[0, side, -len(group) :] = np.arange(
            len(allrows), len(allrows) + len(group)
        )
        allrows.extend(group)
    for key in state["context"]:
        if key.startswith("oppmean_ew"):
            h, name = key[10:].split("_", 1)
            vals = [ew(g, name, int(h)) for g in doc["histories"][1:]]
            if np.isfinite(vals).any():
                ctx[key] = np.nanmean(vals)
    ctx["three_home_count"] = sum(f["home"] for f in fixtures)
    ctx["three_span_days"] = (dates[2].date() - dates[0].date()).days
    override = doc.get("context", {})
    keys(override, state["context"])
    ctx = {k: float(v) for k, v in ctx.items() if np.isfinite(v)}
    ctx.update(override)
    state_stats = array([r["stats"] for r in allrows], state["stats"], np.float64)
    state_arrays = {}
    for target in ("state_1", "state_3"):
        schema = config(target)
        state_arrays[target] = dict(
            history=indices[:, : 2 if target == "state_1" else 4],
            stats=state_stats,
            context=array(
                [{k: ctx[k] for k in schema["context"] if k in ctx}],
                schema["context"],
                np.float64,
            ),
        )
    filtered = [{k: r["stats"][k] for k in STATS if k in r["stats"]} for r in allrows]
    totals = []
    prev_totals = doc.get("previous_totals", [{}, {}])
    if len(prev_totals) != 2:
        raise ValueError("Supply two previous-season summary objects")
    for row in prev_totals:
        v = array([row], style["totals"])[0]
        totals.extend([*v, float(np.isfinite(v).any())])
    context = [float(fixtures[0]["home"])] + [
        (dates[0] - time(g[-1]["date"])).total_seconds() / 86400
        for g in doc["histories"][:2]
    ]
    arrays = dict(
        stats=array(filtered, STATS),
        history=indices[:, :2],
        context=np.array([context], np.float32),
        segments=np.stack(
            [array(r.get("segments", [{}] * 6), SEGMENTS) for r in allrows]
        ),
        extra_context=array([doc.get("extra", {})], config("red")["extra"]),
        style_stats=array([r.get("style", {}) for r in allrows], style["history"]),
        season_factors=array([doc.get("factors", {})], style["factors"]),
        style_context=np.array([totals], np.float32),
    )
    base = arrays["stats"].copy()
    base[:, STATS.index("possession")] = [
        r.get("base_possession", r["stats"].get("possession")) for r in allrows
    ]
    return state_arrays, arrays, base


def style_features(arrays):
    stats = arrays["stats"]
    seg = arrays["segments"].copy()
    for k in ("gf", "ga"):
        col = SEGMENTS.index(k)
        bad = ~np.isclose(seg[:, :, col].sum(1), stats[:, STATS.index(k)])
        seg[bad, :, col] = np.nan
    data = np.concatenate(
        (stats, seg.reshape(len(stats), -1), arrays["style_stats"]), axis=1
    )
    x = np.vstack((data, np.full((1, data.shape[1]), np.nan)))[
        arrays["history"][:, :, -10:]
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        parts = [
            x[:, :, -1],
            np.nanmean(x[:, :, -3:], axis=2),
            np.nanmean(x, axis=2),
            np.isfinite(x).mean(2),
        ]
    parts.extend(
        arrays[k]
        for k in ["context", "extra_context", "season_factors", "style_context"]
    )
    return np.nan_to_num(np.concatenate([p.ravel() for p in parts])).astype(np.float32)


def infer(net, member, arrays, window, extra=0):
    net.load_state_dict(
        {k: torch.tensor(v, dtype=torch.float32) for k, v in member["params"].items()},
        strict=True,
    )
    inputs = Inputs(arrays, Scaler(member["scaler"]), window, extra)
    return net.eval()(*inputs.batch([0]))


def state_output(target, arrays):
    bins = []
    for member in config(target)["members"]:
        net = ThreeMatchSequence(**member["config"])
        p = net.probabilities(infer(net, member, arrays, 20))[0].double().numpy()
        bins.append(p / p.sum())
    dist = np.mean(bins, axis=0)
    point, confidence = tolerance_center(dist[None], 6)
    return dict(point=float(point[0]), mass_within_six=float(confidence[0]))


def card_output(task, arrays, base):
    spec = config(task)
    x = dict(
        arrays,
        stats=arrays["stats"] if spec["enhanced"] else base,
        extra_context=arrays["extra_context"].copy(),
    )
    for i, k in enumerate(spec["extra"]):
        if k not in spec["enabled"]:
            x["extra_context"][:, i] = np.nan
    cfg = SimpleNamespace(**spec["config"], tasks=[task])
    logits = infer(EventGRU(cfg), spec, x, cfg.window, cfg.extra_context_width)[task][0]
    p = (
        torch.nn.functional.softplus(logits) + 1e-6
        if task == "yellow_count"
        else logits.sigmoid()
    )
    vals = p.tolist()
    if task == "yellow_any":
        vals = [1 - v for v in vals]
    return dict(whole=vals[0], segments=vals[1:])


@torch.inference_mode()
def predict(doc):
    states, x, base = assemble(doc)
    result = {k: state_output(k, v) for k, v in states.items()}
    spec = config("style")
    z = style_features(x)
    result["style"] = [
        dict(zip(spec["classes"], proba("style_" + str(i + 1), meta, z)))
        for i, meta in enumerate(spec["forests"])
    ]
    for task in ("red", "yellow_count", "yellow_any"):
        result["yellow_zero" if task == "yellow_any" else task] = card_output(
            task, x, base
        )
    return result
