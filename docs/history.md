# Dated predictions and updates

Run these commands from the extracted folder with Python 3.10+ and the standard library.

```sh
python3 history.py
python3 history.py scores --player Isak --limit 10
python3 history.py assist --opponent Tottenham --date-from 2026-12-19 --date-to 2026-12-19
python3 history.py match_score --option 2
python3 history.py state_1 --kind lock
python3 history.py state_3 --kind validation --limit 50 --offset 50
python3 history.py style --kind preview
python3 history.py red --edition bundled
python3 history.py --update
python3 history.py --watch 60
```

The last two commands contact only the [public matchday feed](https://liv-ynwa.github.io/redadv/data/matchday.json). Update runs once. Transport failures and truncated downloads allow up to two retries. Watch runs immediately, then every 60 minutes until Ctrl+C. No background job is installed. The minimum interval is 15 minutes. Neither command sends your inputs. The offline CLI and MCP never auto-connect. Run the updater with the same home directory as the reader.

A refresh validates publication time, feed completeness, fixture alignment, metrics, types, ranges and duplicate consistency. It extracts only forecast fields in memory. It stores each newer edition atomically under `~/.cache/reds-open/v1/` with the source and projected SHA-256 in the filename. Earlier local copies remain. Use the printed source digest with `--edition` to reopen one, or `bundled` to ignore the cache. Queries use the newest complete edition by default. No merging across dates of publication. Earlier matches can roll off a feed. Corrupt cache files cause an error, and bundled mode remains available. Digest checks cover integrity only. Check the source separately before relying on it. A schema change can require a newer reader.

## Data dictionary

[history.json](../data/history.json) was projected from the 28 Dec 2026 06:53 UTC feed. Its 15,194 rows cover 13 targets. The six player metrics have 14,517 rows across 40 distinct dates and 32 names, including 12 nulls. Each metric has 28 dates with differing coverage. The importer collapsed 196 repeated, identical event estimates on 20 September. A changed value for the same key fails the refresh. The score series has 30 picks on 16 dates. Full-season coverage is unavailable.

- Rows include date (source fixture day), opponent, metric, one-based option, prediction and kind. A player name, style horizon, home flag, interval, confidence or explicit lock timestamp may also appear. Three-game records use their first fixture. Score pairs always put Liverpool first. Null is unknown. Missing records carry no implication of zero. A player filter is a case-insensitive substring. Date limits are inclusive. Pagination starts at offset 0 with 25 records by default and 200 maximum.
- Option 1 is primary. Options have meaning within a metric and edition. The player metrics use [these units](../data/metrics.json). The historical red and yellow_zero values are percentages, the local inference outputs are fractions. yellow_count is in cards. Form uses points, style uses labels, confidence uses fractions. Repeated style dates can differ by lead time.
- A preview is a current forecast, archive a dated pick without a verified lock in this projection. The source identifies lock, replay and validation separately for state. Legacy marks a separate earlier protocol. Style reviews are source-designated pre-match records. Do not infer an independently verified publication time from a fixture date, a lock label or a snapshot date.
- [forecasts.json](../data/forecasts.json) and `forecast.py --edition legacy` preserve the fixed 26 Dec edition for compatibility. The 32 [football questions](../data/questions.json) and 154 judgments are English translations of a separate public snapshot. The source digest identifies the original edition. Question IDs and confidence values are unchanged. Their free text and the [aggregate evaluation](../data/evaluation.json) stay pinned across matchday updates. They require separate review for a new release.

```python
from history import query
rows = query("scores", player="Isak", kind="archive", limit=10)["rows"]
for row in rows:
    print(row["date"], row["opponent"], row["prediction"])
```


## Select a snapshot

`forecast.py`, `history.py` and the four local MCP forecast tools use `latest` by default. This reads the most recent verified local projection, including the 28 December archive when there is no newer cache. Only an explicit update or watch command fetches anything. An already running server reads the new snapshot on its next request.

To repeat a result, take `source_sha256` from the first reply and pass that digest as `edition` in every subsequent request or as `--edition` on the command line. Use `bundled` to bypass the cache. The three summary tools and forecast.py also accept `legacy` for the separate Hull City snapshot, identified by `source_blob`. That snapshot lacks the full history and cannot be used for query_history.

Scores have a date, opponent, home flag and one or two selections. Competition is only supplied by the legacy snapshot. Never invent a second selection. Match dates refer to the source calendar. A local kickoff clock can display the following day. The history search covers multiple fixtures. Add `--kind preview` for the upcoming selection.
