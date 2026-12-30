# Reproducible research exercises

These exercises run in memory on fictional data. They do not download records, update weights or reconstruct the original training pipeline.

```sh
python -m models.demo
python3 examples/calibration.py
python3 evaluate.py --holdout examples/holdout.json
```

The first command needs the pinned dependencies. The other two use the standard library.

1. Read the [training contract](input.md). For your own research, group all players and both team perspectives of a fixture in one partition. Keep a chronological development period, a later selection and calibration period, and an untouched forward evaluation period. Check when every feature and label became available. Fit scales, imputations and any class definitions on earlier data only.
2. The [reference fit](../models/demo.py) fits six player heads and a two-sided goals network. It uses event logits for binary targets, positive count outputs and signed keeper values. The miniature example demonstrates tensor construction and losses. It has no evidence of future accuracy. See the [inference contract](inference.md) for role exclusions, ensemble inputs and score rounding.
3. For Team Outlook, preserve the four historical streams and forecast origins. Evaluate single and three-match state targets separately. Never feed realised state scores into the features. A new scoring reference would define a different target. Style requires a fixed class map across horizons. Card targets distinguish red probability, zero yellows and expected yellows. Do not convert a missing segment to a measured zero.
4. For Football Questions, choose the eligible metric and reference population before the forecast. Build rates with the documented exposure and earlier seasons. End the future label window before moving a training example into a later fold. For minutes compare completed season totals with the previous 38-match season. See [eligibility and timing](question.md).
5. The [calibration exercise](../examples/calibration.py) generates three fictional logits per match, averages them and fits a slope and intercept by minimising binary log loss on the first 160 examples. It evaluates the frozen transform on the remaining 80 cases alongside a single member, an uncalibrated ensemble and a prior-rate baseline. Production goal and assist inference also applies the sigmoid after combining logits. The exercise estimates no production parameters.
6. Record the cohort, cutoff, exclusions, baseline, aggregate errors and calibration before comparing candidates. Choose a route on the selection period, then score the preselected route once on the holdout. Keep alternate picks separate. Never select the best prediction after seeing a result.

The original acquisition code, raw data, identity map, private scoring references, training logs, model selection records and production checkpoints are excluded. No end-to-end trainer for the released models is supplied.
