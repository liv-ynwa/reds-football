# Ask REDS via MCP

## Offline edition

Run `python3 server.py` as a stdio MCP subprocess. It waits for JSON-RPC messages on stdin. Use a client configuration like the following, with the path changed to the extracted script. The server resolves data relative to the script, so it works from another working directory.

```json
{
  "mcpServers": {
    "reds-football": {
      "command": "/absolute/path/to/reds-open/.venv/bin/python",
      "args": ["/absolute/path/to/reds-open/server.py"]
    }
  }
}
```

After [installing the dependencies](../README.md) and activating the virtual environment, run this command in the repository root. It prints the configuration with your actual paths. Merge the entry into your client's existing `mcpServers` object and reconnect. Keep this machine-specific output private.

```sh
python -c 'import json, sys, pathlib; print(json.dumps({"mcpServers": {"reds-football": {"command": sys.executable, "args": [str(pathlib.Path("server.py").resolve())]}}}, indent=2))'
```

Ask the client to list the six tools and run `run_inference` with `family` set to `team_outlook`. With no input document, the six outputs should match the Team Outlook section of [the example results](../examples/all_predictions.json).

| Tool | Arguments | Result |
| --- | --- | --- |
| run_inference | family (team_outlook, redadv, question), optional input object | Local inference. Omitting input uses fictional data |
| get_edition | optional edition | Publication time, digest, fixture, option availability and route descriptions |
| get_prediction | metric required, optional option, player and edition | A saved score pair or matching player estimates with units |
| list_score_forecasts | optional edition | Score selections from that edition, Liverpool first |
| query_history | metric, optional filters and pagination | Dated forecasts from the selected archive edition |
| ask_question | prompt, optional inputs or demo | Saved judgments or a local prediction for a supported question |

Use the [metric keys](../data/metrics.json). For example, ask “Read the edition date, find Isak's scoring forecast, and display the fixture prediction with the home team first. Label both as forecasts.” The player filter is a case-insensitive substring. No match returns an empty array. A missing value returns null. A nonexistent option is a tool error.

Run `python3 -m unittest discover -s tests` to exercise a stdio handshake and tool calls. For inference, point the client at the Python environment with dependencies installed. Keep data private when configuring AI clients. The local server reads verified local files and accepts no file path, shell command, network URL or training operation.

## Hosted Ask REDS

In a client that supports Streamable HTTP, add `https://mcp.redhalflab.com/mcp` as a remote server. Discover tools on connection. Try `get_match_brief` with no arguments or `get_team_form` with `{"scope":"single"}`. Verify the fixture and date before comparing outputs. The hosted service queries published forecasts. Use the local server for `run_inference`. Connecting sends requests to the hosted service. Keep private training data out of those requests.

## History and local questions

The history and question tools also work offline. Use a virtual environment interpreter as shown above. On macOS or Linux use `/absolute/path/to/reds-open/.venv/bin/python`, or on Windows use the full path ending in `.venv\\Scripts\\python.exe`. Do not rely on a GUI client inheriting your terminal environment.

Send each line as a separate message after the initialization handshake.

```jsonl
{"jsonrpc":"2.0","id":0,"method":"tools/call","params":{"name":"run_inference","arguments":{"family":"team_outlook"}}}
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"query_history","arguments":{"metric":"scores","player":"Isak","limit":10}}}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ask_question","arguments":{"prompt":"Question 5"}}}
```

For query_history use [history filters](history.md) with underscores, including date_from, date_to, option, opponent, kind, limit, offset and edition. The updater is a separate user command. For ask_question send prompt and optional inputs, an inline [Question document](question.md). Keep private data out of third-party clients. Use the local command line for sensitive research.


## Client behavior in 1.1.0

The four forecast tools default to `latest`. Call get_edition first, then pin its `source_sha256` in the `edition` argument to get_prediction, list_score_forecasts and query_history. See [edition selection](history.md). A lookup returns a saved prediction. For a fresh calculation use run_inference. Its `input_quality` accompanies the unchanged numeric `output`. See [coverage](guide.md).

For a fictional example send `{"prompt":"Will minutes exceed last season?","demo":true}` to ask_question. For your own data replace demo with inputs. Omission of both never opts you into a fictional question. An invalid input returns `isError: true` and JSON text with a field, expected format and hint. For example `case[2].last_season` means the third named case in the input document. Fix the field before retrying. Do not send private paths, identities or training records.

### Hosted HTTP example

Run `python3 examples/remote.py get_match_brief` with internet access to initialise a session, discover the tool and read its response. This example uses the hosted server's stateless JSON responses. It sends no local files. The server at the other end may run a different version. A missing section means unknown. Do not reconstruct values from rounded answer text.

The companion Worker supports optional `lang` on list_reds_questions and get_reds_answer. Check the live tools/list schema first. When advertised, use `en` (default) or `zh`. A client can use a descriptive User-Agent such as `REDS-Football/1.1.0`, `Content-Type: application/json` and `Accept: application/json, text/event-stream`. Some edge configurations reject the default urllib agent. For a persistent 403, report the request time and response identifier to the operator.
