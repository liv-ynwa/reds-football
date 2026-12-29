"""Portable Team Outlook inference networks."""

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

STATS = (
    "home",
    "gf",
    "ga",
    "shots",
    "shots_against",
    "sot",
    "sot_against",
    "xg",
    "xga",
    "fouls",
    "opponent_fouls",
    "yellow",
    "opponent_yellow",
    "red",
    "opponent_red",
    "rest_days",
    "possession",
    "passes",
    "interceptions",
    "duels_won",
    "tackles",
)
SEGMENTS = (
    "yellow",
    "opponent_yellow",
    "red",
    "opponent_red",
    "gf",
    "ga",
    "shots",
    "shots_against",
    "xg",
    "xga",
    "manpower_end",
    "coarse_clock",
)
CONTEXT = ("home", "own_rest_days", "opponent_rest_days")


class Scaler:
    def __init__(self, state=None):
        self.state = state or {}

    def transform(self, name, x):
        valid = np.isfinite(x)
        state = self.state[name]
        filled = np.where(valid, x, np.array(state["mean"]))
        values = (filled - np.array(state["mean"])) / np.array(state["scale"])
        return np.concatenate([values, valid.astype(float)], axis=-1).astype(np.float32)


class Inputs:
    def __init__(self, arrays, scaler, window, extra_width=0):
        if arrays["history"].shape[-1] < window:
            raise ValueError("Data history shorter than model window")
        self.stats = torch.from_numpy(
            np.concatenate(
                [
                    scaler.transform("stats", arrays["stats"]),
                    np.zeros((1, arrays["stats"].shape[1] * 2), np.float32),
                ]
            )
        )
        self.segments = (
            torch.from_numpy(
                np.concatenate(
                    [
                        scaler.transform("segments", arrays["segments"]),
                        np.zeros((1, 6, arrays["segments"].shape[-1] * 2), np.float32),
                    ]
                )
            )
            if "segments" in arrays
            else torch.zeros((len(arrays["stats"]) + 1, 6, 0))
        )
        h = arrays["history"][:, :, -window:].copy()
        order = np.argsort(h < 0, axis=-1, kind="stable")
        h = np.take_along_axis(h, order, axis=-1)
        self.lengths = torch.from_numpy((h >= 0).sum(axis=-1))
        h[h < 0] = len(arrays["stats"])
        self.history = torch.from_numpy(h.astype(np.int64))
        self.context = torch.from_numpy(scaler.transform("context", arrays["context"]))
        if extra_width:
            if arrays.get("extra_context", np.empty((0, 0))).shape[1] != extra_width:
                raise ValueError("Extra context feature contract mismatch")
            self.context = torch.cat(
                [
                    self.context,
                    torch.from_numpy(
                        scaler.transform("extra_context", arrays["extra_context"])
                    ),
                ],
                dim=-1,
            )

    def batch(self, idx):
        h = self.history[idx]
        return (self.stats[h], self.segments[h], self.lengths[idx], self.context[idx])


class EventGRU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.architecture == "hierarchical":
            self.segment_encoder = nn.GRU(
                len(SEGMENTS) * 2, config.segment_hidden, batch_first=True
            )
            width = len(STATS) * 2 + config.segment_hidden
        else:
            self.segment_encoder = None
            width = len(STATS) * 2 + 6 * len(SEGMENTS) * 2
        self.game_encoder = nn.GRU(width, config.hidden, batch_first=True)
        self.shared = nn.Sequential(
            nn.Linear(
                config.hidden * 2 + (len(CONTEXT) + config.extra_context_width) * 2,
                config.hidden,
            ),
            nn.ReLU(),
        )
        self.heads = nn.ModuleDict(
            {task: nn.Linear(config.hidden, 7) for task in config.tasks}
        )

    def forward(self, stats, segments, lengths, context):
        b, s, w, _ = stats.shape
        if self.segment_encoder is not None:
            _, state = self.segment_encoder(segments.reshape(b * s * w, 6, -1))
            seg = state[-1].reshape(b, s, w, -1)
            available = segments[..., len(SEGMENTS) :].any(dim=-1).any(dim=-1)
            seg = seg * available.unsqueeze(-1)
        else:
            seg = segments.reshape(b, s, w, -1)
        x = torch.cat([stats, seg], dim=-1).reshape(b * s, w, -1)
        lens = lengths.reshape(-1)
        packed = pack_padded_sequence(
            x, lens.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        _, state = self.game_encoder(packed)
        encoded = state[-1] * lens.gt(0).unsqueeze(-1)
        joined = torch.cat([encoded.reshape(b, -1), context], dim=-1)
        shared = self.shared(joined)
        return {name: head(shared) for name, head in self.heads.items()}


def tolerance_center(bins, tolerance=6):
    """Single score that maximises P(|score - actual| <= tolerance) under binned 0-100 probabilities.

    Window = tolerance*2 points made of whole bins; returns (center, probability inside it).
    """
    bins = np.asarray(bins, float)
    width = 100 / bins.shape[-1]
    k = 2 * tolerance / width
    if abs(k - round(k)) > 1e-09:
        raise ValueError("Tolerance window must be whole bins")
    k = int(round(k))
    mass = sum((bins[..., i : bins.shape[-1] - k + 1 + i] for i in range(k)))
    start = mass.argmax(-1)
    return (
        start * width + tolerance,
        np.take_along_axis(mass, start[..., None], -1)[..., 0],
    )


class ThreeMatchSequence(nn.Module):
    def __init__(
        self,
        architecture,
        mode,
        stats_width,
        context_width,
        hidden=32,
        bins=50,
        sides=4,
    ):
        super().__init__()
        if architecture not in ("gru", "tcn") or mode not in (
            "gaussian",
            "distribution",
        ):
            raise ValueError("Unknown three-match model")
        self.config = dict(
            architecture=architecture,
            mode=mode,
            stats_width=stats_width,
            context_width=context_width,
            hidden=hidden,
            bins=bins,
            sides=sides,
        )
        self.project = nn.Linear(2 * stats_width, hidden)
        self.encoder = (
            nn.GRU(hidden, hidden, batch_first=True)
            if architecture == "gru"
            else nn.ModuleList(
                [nn.Conv1d(hidden, hidden, 3, dilation=d) for d in (1, 2, 4, 8)]
            )
        )
        self.join = nn.Sequential(
            nn.Linear(hidden * (sides + 1) + 2 * context_width, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, hidden),
            nn.ReLU(),
        )
        self.out = nn.Linear(hidden, 2 if mode == "gaussian" else bins)

    def forward(self, stats, segments, lengths, context):
        b, s, w, _ = stats.shape
        x = torch.relu(self.project(stats.reshape(b * s, w, -1)))
        lens = lengths.reshape(-1)
        if self.config["architecture"] == "gru":
            _, z = self.encoder(
                pack_padded_sequence(
                    x, lens.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
                )
            )
            z = z[-1]
        else:
            x = x.transpose(1, 2)
            for conv in self.encoder:
                x = torch.relu(
                    x + conv(nn.functional.pad(x, (2 * conv.dilation[0], 0)))
                )
            z = x[
                torch.arange(b * s, device=x.device),
                :,
                (lens - 1).clamp(min=0).to(x.device),
            ]
        z = (z * lens.gt(0).unsqueeze(-1).to(z.device)).reshape(b, s, -1)
        return self.out(
            self.join(torch.cat([z.reshape(b, -1), z[:, 1:].mean(1), context], -1))
        )

    def probabilities(self, raw):
        if self.config["mode"] == "distribution":
            return torch.softmax(raw, -1)
        mu = torch.sigmoid(raw[:, 0]) * 100
        sigma = nn.functional.softplus(raw[:, 1]) + 0.5
        edges = torch.arange(
            0, 101, 100 / self.config["bins"], dtype=raw.dtype, device=raw.device
        )
        cdf = torch.distributions.Normal(mu[:, None], sigma[:, None]).cdf(
            edges[None, :]
        )
        cdf = torch.cat(
            [torch.zeros_like(cdf[:, :1]), cdf[:, 1:-1], torch.ones_like(cdf[:, :1])],
            -1,
        )
        return (cdf[:, 1:] - cdf[:, :-1]).clamp(min=1e-09)
