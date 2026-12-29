"""Portable REDS event and score networks. No filesystem or dataset dependencies."""

import torch
from torch import nn
from torch.nn import functional as F


class ConditionalPool(nn.Module):
    """Continuous context-dependent weighting, plus latest observed state; no risk bins."""

    def __init__(self, features, query):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(features, 16), nn.Tanh())
        self.query = nn.Linear(query, 16)
        self.time = nn.Linear(query, 1)

    def forward(self, x, mask, age, query):
        x = torch.where(mask[..., None], x, torch.zeros_like(x))
        v = self.project(x)
        q = torch.tanh(self.query(query))
        decay = F.softplus(self.time(query))
        z = (v * q[:, None, :]).sum(-1) / 4 - decay * age / 365
        z = z.masked_fill(~mask, -10000.0)
        w = torch.softmax(z, 1) * mask
        w = w / w.sum(1, keepdim=True).clamp_min(1e-08)
        pooled = (v * w[..., None]).sum(1)
        last = (
            (torch.arange(mask.shape[1], device=x.device)[None, :] * mask).max(1).values
        )
        latest = v[torch.arange(len(x), device=x.device), last] * mask.any(1)[:, None]
        return torch.cat([pooled, latest], 1)


class IndependentEventNet(nn.Module):
    def __init__(self, personal, team, context, players):
        super().__init__()
        self.identity = nn.Embedding(players + 1, 8, padding_idx=0)
        self.context = nn.Sequential(nn.Linear(context, 16), nn.Tanh())
        self.team = ConditionalPool(team, 24)
        self.personal = ConditionalPool(personal, 88)
        self.head = nn.Sequential(
            nn.Linear(184, 48), nn.GELU(), nn.Dropout(0.1), nn.Linear(48, 1)
        )

    def forward(self, p, pm, pa, own, om, oa, opp, xm, xa, c, ids):
        ident = self.identity(ids)
        ctx = self.context(c)
        q = torch.cat([ctx, ident], 1)
        home = self.team(own, om, oa, q)
        away = self.team(opp, xm, xa, q)
        person = self.personal(p, pm, pa, torch.cat([q, home, away], 1))
        h = torch.cat([person, home, away, home - away, person * away, ctx, ident], 1)
        return self.head(h).squeeze(-1)


PERSONAL = {
    "P1": [2, 3, 4],
    "P2": [0, 1],
    "P3": [5, 6, 8, 9],
    "P4": [7, 10],
    "P5": [11, 12],
}


class SearchEventNet(IndependentEventNet):
    def __init__(self, personal, team, context, players, config):
        super().__init__(personal, team, context, players)
        self.config = dict(config)
        mask = torch.ones(personal)
        for group, cols in PERSONAL.items():
            if not config[group]:
                mask[cols] = 0
                mask[[i + personal // 2 for i in cols]] = 0
        self.register_buffer("personal_gate", mask)
        cmask = torch.ones(context)
        if not config["D"]:
            cmask[1:11] = 0
            cmask[context // 2 + 1 : context // 2 + 11] = 0
        self.register_buffer("context_gate", cmask)

    def forward(self, p, pm, pa, own, om, oa, opp, xm, xa, c, ids):
        ident = self.identity(ids) if self.config["I"] else c.new_zeros((len(c), 8))
        ctx = self.context(c * self.context_gate)
        q = torch.cat([ctx, ident], 1)
        home = (
            self.team(own, om, oa, q) if self.config["T"] else c.new_zeros((len(c), 32))
        )
        away = (
            self.team(opp, xm, xa, q) if self.config["O"] else c.new_zeros((len(c), 32))
        )
        person = (
            self.personal(p * self.personal_gate, pm, pa, torch.cat([q, home, away], 1))
            if any((self.config[g] for g in PERSONAL))
            else c.new_zeros((len(c), 32))
        )
        return self.head(
            torch.cat([person, home, away, home - away, person * away, ctx, ident], 1)
        ).squeeze(-1)


class SequenceEncoder(nn.Module):
    """Shared team/player encoder; padding does not update recurrent state."""

    def __init__(self, input_features, hidden=32, mode="gru"):
        super().__init__()
        if input_features < 1 or hidden < 1 or mode not in ("gru", "mean"):
            raise ValueError("Invalid sequence encoder dimensions or mode")
        self.input_features, self.hidden, self.mode = (input_features, hidden, mode)
        if mode == "gru":
            self.cell = nn.GRUCell(input_features, hidden)
        else:
            self.project = nn.Sequential(nn.Linear(input_features, hidden), nn.GELU())

    def forward(self, values, step_mask):
        if (
            values.ndim != 3
            or values.shape[:2] != step_mask.shape
            or values.shape[-1] != self.input_features
        ):
            raise ValueError("Sequence tensor/mask shapes disagree")
        mask = step_mask.to(dtype=torch.bool, device=values.device)
        values = torch.where(mask[..., None], values, torch.zeros_like(values))
        if self.mode == "mean":
            projected = self.project(values) * mask[..., None]
            return projected.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        state = values.new_zeros((len(values), self.hidden))
        for step in range(values.shape[1]):
            updated = self.cell(values[:, step], state)
            state = torch.where(mask[:, step, None], updated, state)
        return state


class AutonomousNet(SearchEventNet):
    def __init__(self, personal, team, context, players, config):
        super().__init__(personal, team, context, players, config)
        if config["deviation"]:
            for group, cols in PERSONAL.items():
                if not config[group]:
                    self.personal_gate[[i + 13 for i in cols]] = 0
                    self.personal_gate[[i + 13 + personal // 2 for i in cols]] = 0
        outputs = 2 if config["architecture"] == "exposure" else 1
        self.head = nn.Sequential(
            nn.Linear(184, config["hidden"]),
            nn.GELU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(config["hidden"], outputs),
        )

    def components(self, p, pm, pa, own, om, oa, opp, xm, xa, c, ids):
        if self.training and self.config["identity_dropout"]:
            ids = ids.masked_fill(
                torch.rand_like(ids, dtype=torch.float)
                < self.config["identity_dropout"],
                0,
            )
        ident = self.identity(ids) if self.config["I"] else c.new_zeros((len(c), 8))
        ctx = self.context(c * self.context_gate)
        q = torch.cat([ctx, ident], 1)
        home = (
            self.team(own, om, oa, q) if self.config["T"] else c.new_zeros((len(c), 32))
        )
        away = (
            self.team(opp, xm, xa, q) if self.config["O"] else c.new_zeros((len(c), 32))
        )
        person = (
            self.personal(p * self.personal_gate, pm, pa, torch.cat([q, home, away], 1))
            if any((self.config[g] for g in PERSONAL))
            else c.new_zeros((len(c), 32))
        )
        z = self.head(
            torch.cat([person, home, away, home - away, person * away, ctx, ident], 1)
        )
        if self.config["architecture"] == "direct":
            return (z[:, 0], None)
        lp = F.logsigmoid(z[:, 0]) + F.logsigmoid(z[:, 1])
        event_logit = lp - torch.log((-torch.expm1(lp)).clamp_min(1e-12))
        return (event_logit, z[:, 0])

    def forward(self, *args):
        return self.components(*args)[0]


class R4Adapter(nn.Module):
    def __init__(self, personal, team, context):
        super().__init__()
        self.team = SequenceEncoder(team, 32)
        self.player = SequenceEncoder(personal, 32)
        self.head = nn.Sequential(
            nn.Linear(128 + context, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, p, pm, pa, own, om, oa, opp, xm, xa, c, ids):
        a, b = (self.team(own, om), self.team(opp, xm))
        v = self.player(p, pm)
        return self.head(torch.cat([a, b, a - b, v, c], 1)).squeeze(-1)


class ReliabilityNet(AutonomousNet):
    def __init__(self, *args):
        super().__init__(*args)
        self.role_bias = nn.Embedding(
            5, 2 if self.config["architecture"] == "exposure" else 1
        )
        nn.init.zeros_(self.role_bias.weight)

    def components(self, p, pm, pa, own, om, oa, opp, xm, xa, c, ids, roles):
        if self.training and self.config["identity_dropout"]:
            ids = ids.masked_fill(
                torch.rand_like(ids, dtype=torch.float)
                < self.config["identity_dropout"],
                0,
            )
        ident = self.identity(ids) if self.config["I"] else c.new_zeros((len(c), 8))
        ctx = self.context(c * self.context_gate)
        q = torch.cat([ctx, ident], 1)
        home = (
            self.team(own, om, oa, q) if self.config["T"] else c.new_zeros((len(c), 32))
        )
        away = (
            self.team(opp, xm, xa, q) if self.config["O"] else c.new_zeros((len(c), 32))
        )
        person = (
            self.personal(p * self.personal_gate, pm, pa, torch.cat([q, home, away], 1))
            if any((self.config[g] for g in PERSONAL))
            else c.new_zeros((len(c), 32))
        )
        z = self.head(
            torch.cat([person, home, away, home - away, person * away, ctx, ident], 1)
        )
        if self.config["role_residual"]:
            z = z + self.role_bias(roles)
        if self.config["architecture"] == "direct":
            return (z[:, 0], None, None)
        lp = F.logsigmoid(z[:, 0]) + F.logsigmoid(z[:, 1])
        return (lp - torch.log((-torch.expm1(lp)).clamp_min(1e-12)), z[:, 0], z[:, 1])

    def forward(self, *args):
        return self.components(*args)[0]


AUX = (
    "shots",
    "sot",
    "xg",
    "passes",
    "assists",
    "yellow_cards",
    "red_cards",
    "interceptions",
    "tackles",
    "corners",
    "possession",
    "fouls",
)


class PerformanceGoals(nn.Module):
    def __init__(self, prep):
        super().__init__()
        self.player = nn.Sequential(
            nn.Linear(2 * prep["players"]["features"], 16), nn.GELU()
        )
        self.form = SequenceEncoder(2 * prep["team"]["features"] + 16, hidden=24)
        self.shared = nn.Sequential(nn.Linear(49, 32), nn.GELU())
        self.measure = nn.Linear(32, len(AUX))
        self.goal = nn.Sequential(
            nn.Linear(32 + 2 * len(AUX), 24), nn.GELU(), nn.Linear(24, 1), nn.Softplus()
        )
        self.register_buffer("mean", torch.tensor(prep["mean"]))
        self.register_buffer("scale", torch.tensor(prep["std"]))

    def forward(self, features, rows):
        seq, mask, history, people, present, home, reverse = features
        both = torch.cat((rows, reverse[rows]))
        lookup, inv = torch.unique(history[both], return_inverse=True)
        keep = present[lookup].unsqueeze(-1)
        roster = (self.player(people[lookup]) * keep).sum(1) / keep.sum(1).clamp_min(1)
        encoded = self.form(torch.cat((seq[both], roster[inv]), dim=-1), mask[both])
        a, b = encoded.chunk(2)
        state = self.shared(
            torch.cat((encoded, torch.cat((b, a)), home[both, None]), dim=1)
        )
        ratio = self.mean / self.scale
        offset = ratio + torch.log(-torch.expm1(-ratio))
        numeric = F.softplus(self.measure(state) + offset) * self.scale
        own, opp = ((numeric - self.mean) / self.scale).chunk(2)
        goals = self.goal(torch.cat((state[: len(rows)], own, opp), dim=1)).squeeze(1)
        return (goals, numeric[: len(rows)])


def measured_loss(prediction, targets, scale):
    observed = torch.isfinite(targets)
    diff = (prediction - torch.where(observed, targets, prediction.detach())) / scale
    counts = observed.sum(0)
    return (diff.square().sum(0) / counts.clamp_min(1)).sum() / (
        counts > 0
    ).sum().clamp_min(1)


def keeper_joint(width=13):
    """Signed shot value, save intensity and conceded-goal intensity logits."""
    return nn.Sequential(nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, 3))
