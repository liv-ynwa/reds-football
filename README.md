# REDS Football Forecasts and Analysis

[Quick start](docs/quick-start.md) · [Team Outlook](docs/team-outlook.md) · [Player and Score Forecasts](docs/inference.md) · [Football Questions](docs/question.md) · [MCP](docs/mcp.md) · [Notices](NOTICE.md)

**Version 1.1.0** · [Noncommercial research license](LICENSE.md) · [Model card and evaluation](docs/model-card.md)

The license takes effect on the first official publication of this version. Commercial use requires separate written permission.

REDS includes 16 pretrained targets in three families. It contains inference code, numeric model parameters, synthetic inputs and dated projection archives. Private data sources and original training files are excluded.

| Family | CLI and MCP key | Included models | Example input |
| --- | --- | --- | --- |
| Team Outlook | `team_outlook` | Form over one and three matches, playing style, red card probability, probability of no yellow cards and expected yellow cards | [Team history and fixtures](examples/team_outlook.json) |
| Player and Score Forecasts | `redadv` | Scoring, assists, key passes, clearances plus blocks, tackles, keeper shot value, score | [Pre-match records](examples/prematch.json) |
| Football Questions | `question` | Player judgment, collective judgment, season minutes | [Comparison requests](examples/question.json) |

## Start offline

Use the extracted version 1.1.0 directory. Local predictions, archived forecasts, all 12 [component examples](docs/components.md) and the stdio server work offline once their dependencies are installed. No account, API key or remote MCP connection is required.

## What changed in 1.1.0

- [All match queries](docs/history.md) share the newest local edition. Pin a digest to keep several calls consistent during an update.
- [Check inputs before installing PyTorch](docs/guide.md). Use `python3 inputs.py team_outlook examples/team_outlook.json`. The report separates missing features from model uncertainty.
- Look up [every option and style class](docs/routes.md), examine [evaluation limits](docs/model-card.md) and try the [synthetic calibration exercise](docs/training.md).
- [MCP](docs/mcp.md) reports input errors with field paths and can run a question example with explicit consent. Network access is optional.

No install is needed for the following commands on Python 3.10+. Use [history](docs/history.md) for the 15,194 records in the 28 December edition and any subsequent local refresh. Use `python3 forecast.py --edition legacy` for the fixed 26 December example. [Questions](docs/question.md) are a separately reviewed snapshot.

```sh
python3 history.py scores --player Isak --limit 10
python3 history.py state_1 --kind lock
python3 ask.py "Question 5"
python3 ask.py "Will minutes exceed last season?" --demo
python3 evaluate.py
```

For an optional refresh run `python3 history.py --update`. For ongoing updates while the process runs use `python3 history.py --watch 60`. Neither command changes packaged files. See the [input guide](docs/guide.md), [evaluation](docs/model-card.md), [MCP configuration](docs/mcp.md) and [component gallery](docs/components.md).

## Use MCP offline or query the existing hosted service

Follow the [local stdio setup](docs/mcp.md) to run models with your own inputs. For live reports only, connect to the existing Ask REDS endpoint at `https://mcp.redhalflab.com/mcp` using Streamable HTTP. The two modes have different tools and data editions.

## Family names in code

Use the keys above for CLI arguments, Python calls, MCP requests and the output of `python run.py`. In this edition, select `team_outlook` for team form, playing style and discipline. The identifiers `redadv` and `question` are unchanged. Archive searches and local prompts use English.

## Run all 16 targets offline

The pinned environment was tested with Python 3.13.3 on macOS, CPU inference, PyTorch 2.14.1 and NumPy 2.5.5. Use Python 3.13 for the full install. Run from the repository root or extracted folder.

```sh
python3 tools/verify.py
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Compare your run with the [expected output](examples/all_predictions.json). Each family accepts its own JSON document. For example, run `python run.py team_outlook examples/team_outlook.json`, `python run.py redadv examples/prematch.json` or `python run.py question examples/question.json`. The question command needs only the standard library. In Python use `from run import infer` and call `infer("team_outlook", document)`.

Use only earlier records that you are allowed to process. The examples illustrate structure and do not reproduce any live match. The player models use anonymous embeddings and default to the unknown player representation. See the [model card](docs/model-card.md) for evaluation results and limitations. The optional trainer applies only to the player and score demonstration.

## Read a saved forecast without PyTorch

From the extracted directory, use Python 3.10+ with no extra dependencies. All examples run offline with dependencies installed.

```sh
python3 forecast.py
python3 forecast.py scores --player Isak --edition legacy
python3 forecast.py tackles --option 2
python3 -m unittest discover -s tests
```

The legacy edition was published on 26 December 2026 at 05:41 UTC. It lists Hull City at home. The primary score array is `[2, 1]` in Liverpool-first order. A home-first card should display **Hull City 1–2 Liverpool**. The primary Alexander Isak forecast is **20.61%** for at least one goal. These are saved predictions. The [current feed](https://liv-ynwa.github.io/redadv/data/matchday.json) can change independently.

| File | What you can use |
| --- | --- |
| [forecasts.json](data/forecasts.json) | 15 fixtures with score picks, including the featured fixture. Six player metrics for the featured fixture with 33 options in total, 768 numeric estimates and 40 nulls |
| [metrics.json](data/metrics.json) | Units, targets and output links |
| [networks.py](models/networks.py) | Event pooling, gated and recurrent networks, a joint goalkeeper head and a two-sided score network |
| [server.py](server.py) | Read-only MCP server with six tools and no network calls |
| [example.html](example.html) | Open directly in a browser. Switch score picks and open Match details. The teams are fictional |

## Run a reference fit

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m models.demo
python -m unittest discover -s tests
```

The example fits in memory from [four fictional cases](examples/synthetic.json) and returns six player outputs and two continuous team goal estimates. It never reads the saved predictions. Its numbers illustrate the interface and carry no observed performance claim. Supply an independent JSON file with `python -m models.demo /path/to/cases.json --epochs 5`. Read the [input contract](docs/input.md) first.

## Use the components

Load `styles/components.css` and `components/redadv.js` together and keep the relative `assets/` directory. Assign structured data to the element's `.data` property as shown in [example.html](example.html). The script registers mp-match, mp-matchday, mp-players, mp-trajectory, mp-form, mp-review, mp-discipline, mp-defense, mp-keeper, mp-style, mp-calibration and mp-archive. See [all 12 interactive examples](docs/components.md) and inspect the input JSON on each page.

## Contributing

Run the tests with PyTorch installed. Use only synthetic fixtures in issues, tests and pull requests. Exclude real source rows, labels, credentials, model files and local paths. Report exposure privately to the repository owner without reproducing the records.
