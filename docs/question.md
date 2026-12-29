# Football Questions · Player and Team Comparisons and Season Minutes

Run `python3 run.py question` with only the Python standard library. A document maps your own labels to structured requests. Copy [question.json](../examples/question.json), then run `python3 run.py question /path/to/questions.json`. These models estimate football claims. The separate ask.py helper supports the templates below. An MCP client can prepare the fields for a claim.

## Player and collective comparisons

Use model player for an individual and collective for a group or a team. Specify metric, position family, base, direction, threshold, season and optional prior and factors. [question.json in weights](../weights/question.json) lists metric order, families, eligible pairs, decision levels and feature keys. Unsupported combinations are rejected.

- CB denotes central defenders, FB fullbacks, MF midfielders, W wide attackers, ST strikers and TEAM a whole team. Use the appropriate family for the sample.
- Supply a positive historical reference rate as base. For player comparisons use eligible peers at that position, excluding the focal player. For a group or a team use the corresponding historical group. Keep the comparison independent of future observations.
- Each season entry represents an earlier game in chronological order. Include events, exposure and minutes. For per-90 rates use minutes divided by 90. For ratios use attempts or the agreed denominator. For team rates use one game as exposure. Supply starter, league and home as numeric flags, opponent_rank and possession when known. Prior records also require a season start year. Optional factors use the final twelve feature names. Never include future labels.
- The model compares the future rate to base multiplied by threshold. The default threshold is 1. Use higher, lower, reach or which. Reach uses 90% of the comparison level. Levels are clipped to the saved range and flagged when clipped. For which, yes favors the first side of the comparison. The runner returns a 0–1 probability, confidence and verdict, including uncertain or similar when applicable. This is a statistical judgment about a subsequent window of up to 20 games.
- Two 200-tree classifiers use 40 input features each. The runner computes season, prior, recent and combined log-relative rates and gaps to the threshold. It uses the saved training medians for missing features. Only an eligibility mask and decision lines are retained from the review criteria.

## Season minutes

Use model minutes_forest and two arrays, last_season and current_season. Provide minutes for each team league match, including a zero if the player did not play. Current season observations run through the forecast date. The 300-tree model estimates whether total minutes in a 38-game season will exceed the previous season. It uses the latest fifteen games across the season boundary, the current pace, prior total and minutes share. Confidence below 70% in either direction returns uncertain.

## Portable tree format

The six forest files across Football Questions and Team Outlook have no Python object serialization. Each tree starts at a declared root. A 16-byte little-endian record contains a signed feature index, an unsigned right child or leaf offset and a double threshold or probability. The left child follows its parent. A feature of −1 denotes a leaf. Binary leaves store positive-class probability. Four-class leaves reference a block of four doubles after the node array. No node sample counts, original labels or training rows are stored. See [forest.py](../models/forest.py).

## Dates and season completeness

Use season_year for the current season start year and as_of for the information cutoff, with an explicit UTC offset. By default the cutoff is now and the season starts in July. The cutoff cannot be in the future. Every prior year must be an integer strictly before the current season and rows must be ordered. If played_at or available_at is supplied for a row, include both. They must satisfy played_at ≤ available_at < as_of. Undated rows cannot be checked for exact chronology. Supply all 38 previous league games and 1–38 current games in the minutes arrays. Calendar order and actual minutes coverage must be verified at source. Do not pad unknown games with zeros.

## Ask locally

```sh
python3 ask.py list
python3 ask.py "Question 5"
python3 ask.py "Wirtz"
python3 ask.py "Will player tackles be above 1.1 times baseline?" --demo
python3 ask.py "Will team goals be below 1.2 times baseline?" --demo
python3 ask.py "Will minutes exceed last season?" --input examples/question.json
```

Search by number or exact title fragment returns the English translations of saved judgments. Numbers 24, 25 and 27 have no model judgments. An empty list indicates no published judgment or no title match. The confidence of a saved verdict differs from the probability of a positive claim.

For inference the local parser accepts the three patterns above. For player tackles and team goals you can swap above and below or change the multiplier. Replace --demo with --input and a file outside the kit containing exactly one matching case. The parser overrides its threshold and direction only for comparisons. It cannot infer history from a name. Other metrics use structured requests. A search never silently runs an example.
