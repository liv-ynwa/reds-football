"""Read-only offline MCP server over standard input and output."""

import json
import sys
from forecast import DATA, lookup
import history
from ask import ask
from run import FILES

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
METRICS = ["match_score", *DATA["players"]]


def tool(name, description, properties, required):
    return dict(
        name=name,
        description=description,
        annotations={"readOnlyHint": True},
        inputSchema=dict(
            type="object",
            properties=properties,
            required=required,
            additionalProperties=False,
        ),
    )


TOOLS = [
    tool(
        "query_history",
        "Search dated public projections, newest first. Percentages 0–100. Option defaults to 1. No network.",
        {
            "metric": {"type": "string", "enum": list(history.UNITS)},
            **{
                key: {"type": "string"}
                for key in (
                    "opponent",
                    "player",
                    "date_from",
                    "date_to",
                    "kind",
                    "edition",
                )
            },
            "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            "offset": {"type": "integer", "minimum": 0},
            "option": {"type": "integer", "minimum": 1},
        },
        ["metric"],
    ),
    tool(
        "ask_question",
        "Look up an archived question by number or title, or run a supported comparison with local inputs.",
        {"prompt": {"type": "string"}, "inputs": {"type": "object"}},
        ["prompt"],
    ),
    tool(
        "run_inference",
        "Run Team Outlook (team_outlook), Player and Score Forecasts (redadv) or Football Questions (question). Omit input for a fictional demo. Accepts no filenames or URLs.",
        {
            "family": {"type": "string", "enum": list(FILES)},
            "input": {
                "type": "object",
                "description": "A Team Outlook, Player and Score Forecasts or Football Questions input document",
            },
        },
        ["family"],
    ),
    tool(
        "get_edition",
        "Identify the bundled forecast date, venue, metrics and option counts.",
        {},
        [],
    ),
    tool(
        "get_prediction",
        "Read the fixed 26 Dec edition. Use query_history for other dates. Scores are Liverpool first. Percentages are 0 to 100. Missing is unknown.",
        {
            "metric": {"type": "string", "enum": METRICS},
            "option": {"type": "integer", "minimum": 1},
            "player": {
                "type": "string",
                "description": "Optional player substring for individual metrics",
            },
        },
        ["metric"],
    ),
    tool(
        "list_score_forecasts",
        "Read dated score forecasts in Liverpool-first order. No results.",
        {},
        [],
    ),
]


def call(name, args):
    spec = next((t["inputSchema"] for t in TOOLS if t["name"] == name), None)
    if (
        not spec
        or not isinstance(args, dict)
        or set(args) - set(spec["properties"])
        or set(spec["required"]) - set(args)
    ):
        raise ValueError("Invalid tool or arguments")
    if name in ("query_history", "ask_question"):
        try:
            return (history.query if name == "query_history" else ask)(**args)
        except (
            OSError,
            AttributeError,
            KeyError,
            TypeError,
            IndexError,
            ArithmeticError,
        ) as exc:
            raise ValueError("Invalid request or unavailable edition") from exc
    if name == "run_inference":
        from run import infer, run

        group = args["family"]
        if group not in list(FILES):
            raise ValueError("Unknown family")
        try:
            return {
                "family": group,
                "fictional_example": "input" not in args,
                "output": infer(group, args["input"])
                if "input" in args
                else run(group),
            }
        except ImportError as exc:
            raise ValueError(
                "Install the inference requirements in the MCP Python environment"
            ) from exc
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            ArithmeticError,
            RuntimeError,
        ) as exc:
            raise ValueError(
                "Invalid inference input or unavailable model. Check the schema and verify the bundle."
            ) from exc
    if name == "get_prediction":
        if args["metric"] not in METRICS:
            raise ValueError("Unknown metric")
        return lookup(**args)
    if name == "list_score_forecasts":
        return {
            "published_at": DATA["published_at"],
            "team_order": "Liverpool first",
            "forecasts": DATA["score_archive"],
        }
    return dict(
        published_at=DATA["published_at"],
        source=DATA["source"],
        fixture=DATA["fixture"],
        options={
            "match_score": len(DATA["fixture"]["score"]),
            **{k: len(v["routes"]) for k, v in DATA["players"].items()},
        },
    )


def dispatch(method, params):
    if method == "initialize":
        version = params.get("protocolVersion")
        return dict(
            protocolVersion=version if version in PROTOCOLS else PROTOCOLS[0],
            capabilities={"tools": {}},
            serverInfo={"name": "reds-football", "version": "1.0.0"},
        )
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method != "tools/call":
        raise LookupError()
    try:
        value = call(params.get("name"), params.get("arguments", {}))
        return dict(
            content=[{"type": "text", "text": json.dumps(value, ensure_ascii=False)}]
        )
    except ValueError as exc:
        return dict(isError=True, content=[{"type": "text", "text": str(exc)}])


def serve():
    for line in sys.stdin:
        result = {"jsonrpc": "2.0", "id": None}
        try:
            req = json.loads(line)
            if (
                not isinstance(req, dict)
                or req.get("jsonrpc") != "2.0"
                or not isinstance(req.get("method"), str)
            ):
                raise ValueError()
            if "id" not in req:
                continue
            result["id"] = req["id"]
            params = req.get("params", {})
            if not isinstance(params, dict):
                raise ValueError()
            result["result"] = dispatch(req["method"], params)
        except json.JSONDecodeError:
            result["error"] = dict(code=-32700, message="Parse error")
        except ValueError:
            result["error"] = dict(code=-32600, message="Invalid request")
        except LookupError:
            result["error"] = dict(code=-32601, message="Method not found")
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    serve()
