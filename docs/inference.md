# REDS Adv · Player and Score Forecasts

Use Python 3.13 with the pinned CPU-tested environment. The release was tested on CPU with Python 3.13.3 and PyTorch 2.14.1. From the unpacked folder run the following commands.

```sh
python3 tools/verify.py
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py
python predict.py examples/prematch.json
```

On Windows activate the environment using `.venv\Scripts\activate`. After installation, inference works offline and reads no external data. No training or credentials are required. Compare your output with [prediction.json](../examples/prediction.json). A tiny floating-point difference is expected across machines. The synthetic example returns a 1–1 score pick, about 25.33% for the midfielder to score and about +0.743 goals of keeper shot value. These are not recommendations or recorded outcomes.

Use a JSON object from your own application as follows.

```python
import json
from pathlib import Path
from models.pretrained import predict

case = json.loads(Path("examples/prematch.json").read_text())
result = predict(case)
print(result["match_score"]["pick"])
print(result["players"][0]["scores"])
```

## A single pre-match request

Copy [prematch.json](../examples/prematch.json) outside the project. Replace the fictional inputs and run `python predict.py /path/to/fixture.json`. This schema is separate from the optional reference trainer. Acceptable feature names and exact ordering are in [inputs.json](../models/inputs.json). Keys are case sensitive. Features can be omitted or null when unknown. Provide numbers in their original units and use zero for a measured zero. Do not pre-standardize or pass target-game observations.

| Field | Meaning |
| --- | --- |
| as_of, kickoff | ISO 8601 times with offsets. as_of is the information cutoff and must precede kickoff |
| home | Boolean for the focal team. Goals always follow focal team then opponent |
| own, opponent | Prior matches from each side's perspective in increasing time order. Both histories are required |
| opponent_context | Optional pre-aggregated opponent indicators described below |
| players | Optional list. Omit for team-only inference. Each player needs a display name, a role and a nonempty history. Optional creation and slots objects are described below |

Each history entry has played_at, available_at and stats. Use the publication time of the last included observation as available_at. Timestamps must satisfy played_at ≤ available_at < as_of. Team records must predate the UTC fixture day. Player event models consume at most 30 prior steps. Count heads take the latest 16 slots and keeper value the latest eight, masking games younger than 72 hours. The additional count observation must be older than 72 hours. The score model takes ten earlier games per side. Ages in player models use fractional days before as_of. Score ages use calendar days before kickoff. Preserve chronological gaps. Only use information known at the cutoff.

### Player inputs

* Role codes G, D, M, F, U mean goalkeeper, defender, midfielder, forward and unknown. Use the known role wherever possible. The code skips keeper value for other roles and skips tackles and clearances for goalkeepers. Out-of-scope predictions are null.
* Use the person fields with goals excluding own goals and shootouts, official assists, 0/1 participation flags, minutes, shot and pass counts, xG in goals and aerial counts. Include earlier clearance_blocks and tackles when available. Keeper fields are signed non-penalty shot value, accurate sweep and claim fractions and their respective opportunity counts. Undefined rates stay null. Preserve unmatched coverage as unknown.
* For opponent_context take the opponent's last five games in 120 days. Aggregate defender duel wins divided by attempts and rates per 90 using summed minutes for the corresponding players. Use keeper saves and goals conceded per 90, distinct player counts, days since the newest game and number of games. For counts and keeper value, context with a latest age under three days is hidden.
* For creation, use trailing means over at most eight available appearances or matches. Player fields use the candidate's own history. Teammate fields average the other players per game before rolling. Opponent fields use per-game means for participants with minutes. Round fields use eligible single-game team totals for key passes, expected assists, accurate crosses and shots, respecting both publication time and the 72-hour lag. Use a consistent definition of each statistic.
* Names are display-only. Slot zero is the default unseen-player representation. Enabled identity tables retain learned vectors with their rows reordered independently by target. The original mapping is excluded. Advanced users may pass a target-specific integer slot for controlled sensitivity tests. Slot numbers do not identify named players and are not portable across targets or releases. Leave them out for normal use. A club deployment with private identity matching and richer inputs may give different probabilities.

### Team and score inputs

Combine team and score_team fields in a team's stats. gf and ga are goals scored and conceded. sot means shots on target, opp marks the opposing side, second refers to second-half goals, gap_days is the prior rest interval, possession is in percentage points. Include set-piece counts where available. Pairs of zero shot totals or zero xG for both sides are masked in player model histories. For player aggregates, compute the mean, maximum and observed count among players who appeared. played and unused_observed are counts. starter_minutes is the mean among participating starters.

Each team entry can include a roster array of earlier individual vectors. Use score_roster fields with appeared and starter flags, goal and card counts, playing minutes and technical statistics. Set role_D, role_F, role_G and role_M to one-hot values. Set statistics for unused players to null. Each previous_ value is a mean from that same player's preceding three team records, excluding the current record and ignoring missing entries. The script masks absent rosters and imputes missing numeric values using the packaged train-only statistics. Incomplete inputs can materially change the estimate.

## Outputs and scope

Goals and assists are percentages for at least one event. Three networks per task are averaged in logit space before slope and intercept calibration. The key-pass context model and the two base defensive count models use softplus. Keeper reliability uses signed regression rescaled into goals. The score network returns two continuous estimates and rounds each with floor(x + 0.5). The [model card](model-card.md) describes evaluation limits. Only the seven primary routes have pretrained parameters here. Other saved forecast options remain available for inspection.

All tensors are numeric JSON. The reader verifies the file digest, exact parameter names and shapes before use. The included checksum manifest checks file consistency. It does not authenticate a third-party distributor. The package excludes source databases, raw training examples, observed labels, player-ID vocabularies, training logs and original checkpoints. The filtering audit does not establish that learned parameters reveal no information about training.
