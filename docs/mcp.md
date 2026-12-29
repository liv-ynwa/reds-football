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
| get_edition | none | Publication time, fixture and option counts |
| get_prediction | metric required, optional integer option and string player | A saved score pair or matching player estimates with units |
| list_score_forecasts | none | Score selections from the bundled edition, Liverpool first |
| query_history | metric, optional filters and pagination | Dated forecasts from the selected archive edition |
| ask_question | prompt, optional inputs | Saved judgments or a local prediction for a supported question |

Use the [metric keys](../data/metrics.json). For example, ask “Read the edition date, find Isak's scoring forecast, and display the fixture prediction with the home team first. Label both as forecasts.” The player filter is a case-insensitive substring. No match returns an empty array. A missing value returns null. A nonexistent option is a tool error.

Run `python3 -m unittest discover -s tests` to exercise a stdio handshake and tool calls. For inference, point the client at the Python environment with dependencies installed. Keep data private when configuring AI clients. The local server also reads a fixed snapshot and accepts no file path, shell command, network URL or training operation.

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
