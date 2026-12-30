# Prepare a local input

The three runners accept different JSON objects. Start with a copy of the indicated file outside this folder. Keep your data private. Run the inspection command with that path. It checks the supplied structure, chronology and fields without executing a model, and counts supplied, non-null fields without printing your input values. Counts include optional fields and context the runner may derive. Low coverage can change the result. Counts alone cannot validate the source, units, or timing.

| Model | Input contract | Inspect a fictional request |
| --- | --- | --- |
| Team Outlook | [Team histories](team-outlook.md) · [example](../examples/team_outlook.json) | `python inputs.py team_outlook examples/team_outlook.json` |
| Player and Score Forecasts | [Team and player inputs](inference.md) · [example](../examples/prematch.json) | `python inputs.py redadv examples/prematch.json` |
| Football Questions | [Reference rates and minutes](question.md) · [example](../examples/question.json) | `python inputs.py question examples/question.json` |

Omit the file to print the exact field lists. For example, `python inputs.py team_outlook` prints state stats, overrides, style factors, prior totals, segment and extra fields. Only include optional, precomputed features whose definitions you can match. Leave unknown fields absent or null. Fields with a real measured zero use 0. Do not infer proprietary factors from their names.

1. Choose the side, forecast time and future fixtures. Convert kickoff and availability to offset-aware timestamps. Create one row per prior match from the relevant side's perspective. Sort oldest first. Omit observations unavailable at forecast time. Preserve gaps.
2. For Team Outlook, supply the four ordered streams and three fixtures. For Player and Score Forecasts, supply two team streams and optional histories for each player. A focal home game uses true in the fixture and 1 in a historical numeric home field. Team goals 2 for and 1 against become gf 2 and ga 1 from that team's perspective. Count shots on target separately. Record 54% possession as 54. Use unscaled observations. Preserve anonymous identity defaults.
3. For Football Questions, 45 minutes produces exposure 0.5 for a per-90 metric. An example of two tackles over 45 minutes is events 2 and exposure 0.5. A peer average of 2.2 per 90 and multiplier 1.1 means a 2.42 comparison level. Never use season-end reference rates for earlier questions.
4. Use `python run.py FAMILY /path/to/document.json` with the family from the table. Check warnings first. The optional [synthetic training demo](input.md) uses a separate schema. No acquisition scripts or training data are supplied.


## Interpreting coverage

All three checks run on the Python standard library. A successful check cannot guarantee that the tensors will load, the source definitions match or the predictions are accurate. Supplied zeros count as observations. Nulls, omitted fields and empty groups are distinguished from measured zeros. The denominator includes optional fields. The context override count includes fields normally derived from the schedule and histories. The external context counts isolate the 17 and 25 fields that the two state runners do not derive. Card counts use each target's enabled fields.

```sh
python3 inputs.py team_outlook examples/team_outlook.json
python3 inputs.py redadv examples/prematch.json
python3 inputs.py question examples/question.json
python run.py team_outlook examples/team_outlook.json --report
```

Only the last command requires inference dependencies. Plain run.py preserves the original JSON output and prints coverage notices on stderr. Use `--report` for the report and result in one JSON object. Python callers can use `from inputs import inspect` and call `inspect(family, document)` before `infer`.

A Team Outlook input with no season factors receives `demonstration_only`. Other inputs receive `review_coverage`, which does not certify them. The synthetic example has three games per stream, no season factors and sparse context. A missing style factor can change which branch a tree follows. State probability mass within six points measures distribution concentration. It can increase as fields disappear. Never interpret this as evidence that incomplete data improves accuracy. No empirical acceptance threshold is claimed. The checks never rescale predictions or fill unknowns with guessed measurements.

For a new player, omit slots. Names are for display. Anonymous embeddings cannot reproduce a named player's published forecast. Use the saved archive to see those forecasts.
