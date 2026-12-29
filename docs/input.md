# Bring your own football data

For pretrained predictions use the [single-fixture contract](inference.md). This page describes the optional training example.

You need no raw records to browse, query or display the supplied forecasts. For a new fit, obtain data you are permitted to process. Prepare it on your own machine. Keep private inputs outside the release directory.

## What to collect

| Source | Required information | How it is used |
| --- | --- | --- |
| Schedule | Internal match key, teams, kickoff with offset, venue, competition | Join perspectives and impose a time cutoff. Drop source identifiers before creating the demo JSON |
| Player participation | Internal player key, position, known squad status, starting status, appearance and minutes | Build a pre-match candidate set and separate a known absence from unknown coverage |
| Scoring and passing | Credited goals, official assists, shots, shots on target, expected goals, key passes, crosses, touches in the box and aerial duels | Exclude own goals and shootouts from individual scoring. Use official assist credit. Keep unknown totals null |
| Defence | Clearances, shot blocks and ground tackles | Sum clearances and shot blocks only when both are measured. Apply consistent event definitions |
| Goalkeeper | Keeper on duty, shot outcome, penalty flag and expected goals on target faced | Use complete non-penalty on-target coverage for the responsible keeper. Exclude shootouts and own goals. Leave incomplete or ineligible cases null |
| Team match totals | Final goals for and against, shots, shots on target, xG, set pieces and the auxiliary measures below | Use each team's own earlier games. Do not substitute only head-to-head games |
| Availability log | Time each input or correction became usable | A late correction cannot be used in an earlier forecast |

A shot sample with non-penalty on-target values 0.30 and 0.45 and one goal gives a keeper label of −0.25. No eligible shots gives an unknown label under this contract. Keep full-match coverage and any goalkeeping changes verifiable. Never assign a keeper zero to an outfield player.

## JSON contract

Copy [synthetic.json](../examples/synthetic.json) to a private location. Regenerate the fictional example with `python3 examples/generate.py`. Its numbers exercise the code paths independently and do not describe a consistent real match log.

* The root has `training` (at least two cases) and `forecast` (one case). Each case has a timezone-aware ISO 8601 `kickoff`, a boolean `home` for the focal team and three arrays `player`, `own`, `opponent`. Order each array oldest first. Use a preselected player and their two teams' histories. If building many cases from the same fixture, deduplicate or reweight team examples in your own trainer.
* A sequence entry contains `played_at`, `available_at` and `stats`. Timestamps must satisfy played_at ≤ available_at < that case's kickoff. Use the latest availability of the fields included. Elapsed days are derived automatically. Omit padding steps. Use null for an unknown field and zero for a measured zero.
* Player stats in feature order are goals, assists, started, appeared, minutes, shots, sot, key_passes, xg, box_touches, crosses, aerial_won and aerial_total. Use numeric 0/1 for observed flags. Minutes are elapsed playing minutes. xG is in goals. Other fields are counts. Team stats are home (0/1), gf, ga, shots, opp_shots, sot, opp_sot, xg, opp_xg, setpiece and opp_setpiece. Use the same set-piece definition across all games.
* Each training case adds `labels_available_at` after its kickoff and strictly before the forecast cutoff. Its `labels` object contains scores and assist (0/1), key_passes, clearance_blocks and tackles (nonnegative integers), keeper_shot_value (signed goals), score (two nonnegative integers in focal-team order), own_aux and opp_aux. The six individual targets may be null. Use null for ineligible players. A head with no usable labels returns null. The forecast case has no labels.
* Both auxiliary objects use shots, sot, xg, passes, assists, yellow_cards, red_cards, interceptions, tackles, corners, possession and fouls. Possession is percentage points. Missing auxiliary measures use null. Keep the opponent's own totals in opp_aux.

Build player histories by stable keys before stripping them. Preserve each historical home/away perspective. The demo standardizes historical features with training-only statistics and appends missing indicators. Empty streams are padded internally. At least one player and one team history step must exist across training cases. The runner checks timestamps and target shapes. The data owner must verify source rights, event attribution, eligibility and completeness.
