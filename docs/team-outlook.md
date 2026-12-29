# Team Outlook · Form, Playing Style and Discipline

Run `python run.py team_outlook` for a fictional example. Copy [team_outlook.json](../examples/team_outlook.json) outside the package and supply your document with `python run.py team_outlook /path/to/team_outlook.json`. The command computes six pre-match outputs locally. Inference runs offline using the supplied data.

| Output | Interpretation |
| --- | --- |
| state_1 | Team form score for the next league game and model mass within six points |
| state_3 | Mean form score over the next three games and mass within six points |
| style | Four probabilities for each of the next three games. These describe patterns of play, without a quality ranking |
| red | Probability of one or more red cards for the focal side |
| yellow_zero | Probability of zero yellow cards, computed as one minus the any-yellow probability |
| yellow_count | Expected yellow cards in card units |

The form model uses five temporal convolution networks per horizon. Their distributions are averaged across 50 two-point bins. The point estimate centers the highest-mass twelve-point interval. The reported mass is model confidence in that interval. Style uses three 200-tree classifiers, one for each lead time. The card models are hierarchical recurrent networks. Red uses 20 matches with schedule context. Zero-yellow and yellow count use 10 with player aggregates and combined context respectively. Whole-match and six segment estimates are separate heads. Probabilities are on a 0–1 scale.

## Inputs

* Use a timezone-aware ISO 8601 as_of timestamp and three chronological fixtures with kickoff and boolean home from the focal side's perspective. Histories are four arrays in order, the focal side followed by opponent one, two and three. Each contains earlier games from that side's perspective, oldest first. Each observation has date, available_at and stats. Only use observations available strictly before as_of. Keep all three opponents on this same information cutoff.
* The [state contract](../weights/state_3.json) starts with the list of 50 stats fields. Use natural units, counts, percentage-point possession, rest in days, xG in goals and numeric 0/1 for historical home. Omit unknown features or use null. The model consumes 20 steps per side. Supply longer histories to improve the decayed summaries. No historical state scores enter the model.
* The runner computes decayed averages with five- and twenty-match half-lives, venue and schedule summaries. Optional context can supply the named compact factors in the same contract, including prior-season averages, games played, earlier player ratings and information on known participants. The single-match route selects its own 75 fields. Explicit inputs override calculated summaries. Every factor must be available at the forecast origin.
* Card and style context uses fixture venue, rest days and optional extra totals. See the extra key in [the card manifest](../weights/red.json). Use prior-season player aggregates and current-season records only through as_of. base_possession can preserve the original recorded value if stats.possession is enriched. A missing segments array is allowed. When supplied, it contains six chronological 15-minute objects per previous game with fields from SEGMENTS in [team_outlook_networks.py](../models/team_outlook_networks.py).
* Style supports prior-match fields under each entry's style object, plus precomputed factors and previous_totals for the focal side and first opponent. The names are in [style.json](../weights/style.json) under history, factors and totals. Prior-season player totals are per team game and require adequate coverage. Exclude end-of-season totals until available. The runner aggregates the latest game, three-game and ten-game means plus observation fractions. Unavailable style fields are zero-filled after coverage aggregation. Predictions from sparse inputs are for testing only.

## Scope

These inference models omit internal histories, scoring references, training metrics and model selection logs. A club's precomputed inputs are needed to reproduce its particular match. The included sample has sparse fictional inputs and demonstrates the interface only.
