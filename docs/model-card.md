# REDS Model Card and Forecast Evaluation · 1.1.0

REDS supports noncommercial research on football forecasting. Inputs are user-supplied. No provider access, live squad resolution, original training histories or score reference system is included. The Football Questions input validator checks chronology and the previous season length. Identity mappings, unavailable context and changed data coverage can materially affect estimates. No fairness, calibration or cross-league generalization guarantee is established. Do not use for wagering decisions.

| Family | Targets and method | Evidence and gaps |
| --- | --- | --- |
| [Team Outlook](team-outlook.md) | Temporal networks forecast form over one and three matches. Decision forests classify playing style. Recurrent networks estimate card probabilities and counts. | The evaluation separates locked forecasts, replays and validation records. Card outcomes are unavailable. |
| [Player and Score Forecasts](inference.md) | Six player targets and team scores | Archived primary scores can be compared with team results. No player-level outcomes or identity mapping |
| [Football Questions](question.md) | Two claim forests and one minutes forest | Archived judgments and synthetic consistency tests. No independently labeled future windows |

## Forecast evaluation · 28 December 2026

Run `python evaluate.py` for the [aggregate results](../data/evaluation.json). The 28 December 2026 edition is keyed by the same source digest as the [prediction archive](history.md). Run `python evaluate.py --public-feed /path/to/matchday.json` to recompute from an authorized public edition outside this folder. An updated source can change results. Only aggregates are emitted. No source file or individual outcomes are bundled.

| Series | Completed sample | Error or correct picks | Comparison |
| --- | ---: | --- | --- |
| First score pick | 15 of 26 completed fixtures in feed | 1 exact, 6 result directions, 0.867 goals MAE per side | Always 1–1 gives 1 exact, 5 directions, 0.933 MAE |
| Single-match form, lock | 11 | 9.03 points MAE, 5 inside interval | Constant 50 gives 11.62 MAE |
| Three-match form, lock | 8 | 7.88 points MAE, 2 inside interval | Constant 50 gives 6.88 MAE |
| Single-match form, validation / replay | 266 / 20 | 8.94 / 8.37 points MAE | Constant 50 gives 12.37 / 9.69 |
| Three-match form, validation / replay | 247 / 19 | 6.71 / 5.39 points MAE | Constant 50 gives 10.40 / 5.37 |
| Style, leads 1 / 2 / 3 | 10 / 9 / 8 | 5 / 5 / 5 exact labels | Overlapping fixtures |

The score sample spans 23 August to 26 December 2026. No alternative picks are selected after the game. MAE averages absolute errors, with both teams weighted equally for scores. Interval endpoints count as inside. The constant 50 baseline beats the three-game model on this small lock sample. Review timing, inclusion, reference construction and route versions have not been independently verified. Replays, validation and lock samples can overlap. These figures describe the site archive only. They cannot establish current production accuracy. This evaluation does not measure individual player forecasts, card outcomes or Football Questions.

For other tasks use your own held-out pairs with `python evaluate.py --holdout /path/to/pairs.json`. Example fictional input is `{"red":[[0.25,1]],"tackles":[[1.6,2]]}`. Binary predictions must be fractions and outcomes 0 or 1. The function reports Brier score for scores, assist, red, yellow_zero, player, collective and minutes_forest. For player and collective use the claim probability, not confidence. Continuous targets use MAE. Holdouts stay local.

## Player and Score Forecasts · Architectures and Definitions

The primary use is learning how team and player histories enter a pre-match forecast. The saved edition describes Liverpool. Predictions across players are separate marginal estimates. They need not sum to 100%. Multiple options may be strongly correlated.

| Target | Forecast and interpretation |
| --- | --- |
| scores, assist | Percentage chance of one or more goals or official assists, respectively. A value of 20 means 20% |
| key_passes | Expected number of key passes |
| clearance_blocks | Expected sum of clearances and shot blocks |
| tackles | Expected ground tackles |
| keeper_shot_value | Signed difference in goal units. Positive means fewer goals conceded than the non-penalty on-target chance value would suggest |
| match_score | The saved edition gives discrete score selections. The demo returns continuous goals for the focal team and the opponent |

## Pretrained routes

The [inference runner](inference.md) uses 11 saved networks across seven primary targets. It includes two three-member event ensembles, three count networks, one keeper reliability network and one team score network. The release was checked against the original CPU inference code using synthetic inputs with default and matched anonymous embeddings and a short-rest scenario. Maximum absolute difference across those examples was below 0.000001. This verifies numerical agreement for matched features and slots only. It measures no real-world accuracy.

## Architectures and optional trainer

The model code includes ConditionalPool, IndependentEventNet, SearchEventNet, AutonomousNet, ReliabilityNet, SequenceEncoder, R4Adapter, keeper_joint and PerformanceGoals. The event network weighs older matches with a query-dependent decay, combines the most recent and pooled states, then combines personal and two team streams. Gating switches groups of historical features on or off. The score network pairs both team perspectives, estimates 12 auxiliary measures and uses both sides to predict goals. The inverse softplus offset uses a numerically stable equivalent for large means.

The compact trainer fits six separate SearchEventNet instances. Binary heads use a logits loss. Count heads apply softplus and squared error. The goalkeeper head uses signed squared error. The team network uses masked auxiliary loss plus squared goal error. The demonstration uses only venue as context, index zero for identity, masked roster features and one focal player per case. It excludes production feature enrichment, calibration, ensemble selection, role filtering, private dictionaries and the integer score selection policy. Additional architectures are available for experimentation. The local fit cannot reconstruct the published forecasts.

## Evaluating extensions

Keep every player and both sides of a match in the same chronological fold. Fit preprocessing on the training partition. Reserve the most recent period for evaluation. Compare percentage probabilities divided by 100 with a past-only rate baseline using Brier score or log loss. Compare counts and keeper value with prior averages using MAE. Report exact score, result direction and per-team goal error separately. Publish denominators, date range, label coverage and whether forecasts were locked before kickoff. Do not select the better of two options after the match. The snapshot contains no evaluation labels or independent accuracy estimate.

## Snapshot provenance

The source URL, Git blob identifier and UTC publication time in the JSON identify the public edition used for projection. The identifier refers to the source file. The smaller projection has its own SHA-256 digest in the manifest. Options are one-based and local to each metric. Option 1 is primary. Null means no published value. Historical score selections include the featured match once. The fixture date is the edition's date field, not a local kickoff timestamp.


## Input sensitivity and local scoring

In the fictional Team Outlook example, the one-match point is 48 with mass 0.4990 and the three-match point is 44 with mass 0.6792. Keeping only home, gf, ga, shots, shots_against, sot, sot_against, possession, fouls, yellow and red in each stats row and removing segments, extra and context changes those to 54 with mass 0.7144 and 52 with mass 0.8717. Expected yellow cards change from 0.946 to 1.374. This is one software sensitivity test with no observed outcome. It does not estimate predictive performance.

Across the three style forests, season factors account for 57.9%, 60.9% and 54.9% of non-leaf splits. On the original fictional example, 196, 189 and 189 trees out of 200 per horizon traverse at least one missing season factor. Split counts cannot measure accuracy loss. Check [feature coverage](guide.md) before interpretation.

Run `python3 evaluate.py --holdout examples/holdout.json` for a [fictional example](../examples/holdout.json). Each target accepts pairs in prediction, observation order. Supply probabilities as fractions, dividing saved percentages by 100. For match_score use two nonnegative integer pairs in the same team order. The report counts exact and direction matches and averages the absolute error over both sides. For style use a stable ID, short label or archive label from the [catalogue](routes.md). Evaluate each horizon separately. The calculator reads your file locally and reports only aggregate values. Keep missing outcomes out of the pairs and report their count separately. The state scoring reference is excluded, so independent state evaluation requires compatible labels.
