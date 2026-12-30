# REDS quick start

Run the following commands from the cloned repository or extracted folder. Read the [noncommercial research license](../LICENSE.md) before use.

## Explore the archive

The following commands use only the Python standard library. The first lists the ten most recent archived scoring probabilities for Isak. The second looks up the question about Wirtz and Szoboszlai at number 10. The last displays aggregate results for forecasts with available outcomes.

```sh
python3 history.py scores --player Isak --kind archive --limit 10 --edition bundled
python3 ask.py "Question 5"
python3 evaluate.py
```

For this edition the most recent archived estimate is 20.61% against Hull City. Use [history filters](history.md) to change the date, player, metric or forecast option.

## Check your inputs offline

```sh
python3 inputs.py team_outlook examples/team_outlook.json
python3 inputs.py redadv examples/prematch.json
python3 inputs.py question examples/question.json
```

These checks need only the Python standard library. Inspect missing feature groups and [option definitions](routes.md) before interpreting output. The supplied examples are fictional.

## Run the models

Use Python 3.13 and the pinned environment for all three families. The examples use fictional data.

```sh
python3 tools/verify.py
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python tools/verify.py
python run.py team_outlook examples/team_outlook.json --report
python run.py redadv examples/prematch.json
python run.py question examples/question.json
```

On Windows use `.venv\\Scripts\\activate` to activate the environment. The [expected JSON](../examples/all_predictions.json) uses the same family keys as the CLI and [MCP](mcp.md). For your own predictions, start with the [input guide](guide.md). Keep your own records outside the extracted folder.

## Inspect the forecasts

Open the [interactive examples](components.md) in a browser. Review the [model card and evaluation](model-card.md) before interpreting the output. Published predictions and demo inputs cover different scenarios.
