# Forecast options and style classes

Version 1.1.0 keeps the order of the bundled forecast series. Use the metric and the one-based option together. The same option number can mean a different method on another target. Record the edition digest as well. [catalog.py](../catalog.py) contains the machine-readable mapping. In Python use `catalog.routes("scores")` or `catalog.STYLE_LABELS`.

| Target | Methods in option order, starting at 1 |
| --- | --- |
| scores | Calibrated full-feature ensemble, recurrent adapter, independent control, reliability-selected |
| assist | Calibrated full-feature ensemble, independent control, reliability-selected |
| key_passes | Extended full-feature, extended recurrent adapter, extended independent control, extended reliability-selected, base full-feature |
| clearance_blocks and tackles | Base full-feature, base recurrent adapter, base independent control, base reliability-selected, then the same four methods with extended context |
| keeper_shot_value | Reliability-selected, full-feature, recurrent adapter, independent control, joint goalkeeper network |
| match_score | Primary score, alternative score when supplied |

Only option 1 has local weights for each target. Other options are saved projections. Full-feature models use the target's available input groups. The recurrent adapter uses a gated recurrent sequence. Independent controls use a separate feature selection strategy. The reliability route uses a validation-selected network. Extended variants add historical context to base personal and team sequences. Key passes use chance creation context. The joint goalkeeper network estimates related keeper tasks together. The labels describe method families, not exact training runs. New upstream orders require fresh verification. Historical option numbers alone cannot prove an identical weight revision across dates.

A score option is a selection, not a second set of weights. The local score model rounds each side's goal estimate with floor(x + 0.5). It cannot recreate every historical alternative. get_edition lists methods and indicates which options exist for the featured fixture. A supplied route can still have a null estimate for an individual player.

## Style IDs

| Stable ID | Local probability key | Archive label |
| --- | --- | --- |
| low_cards | fewer cards | Lower cards, Lower opposition cards, Lower bookings, Lower opposition bookings |
| own_attack | higher own attacking volume | Higher xG, Higher shots, Higher dangerous attacks, Lower opposition possession |
| opponent_attack | higher opposing attacking volume | Higher activity, Higher opposition shots, Higher opposition dangerous attacks, Higher opposition possession |
| high_cards | more cards | Higher bookings, Higher opposition bookings, Higher cards, Higher opposition cards |

The archive uses “Higher activity” for the opponent's xG trait. The original text stays intact. The rows correspond to the four probability columns in order for all three horizons. query_history adds style_id to style rows. Unrecognised descriptions receive null. The IDs describe learned match profiles. They do not establish tactical intent.
