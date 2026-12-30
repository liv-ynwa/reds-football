"""Read-only offline MCP server over standard input and output."""

import json
import sys
from forecast import DATA, lookup, list_scores, edition_info
from inputs import inspect, InputError
from catalog import VERSION, FAMILIES
import history
from ask import ask, NeedsDocument
from run import FILES, ROOT, infer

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
        {
            "prompt": {"type": "string"},
            "inputs": {"type": "object"},
            "demo": {
                "type": "boolean",
                "description": "Use fictional inputs for a supported question template.",
            },
        },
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
        "Identify the current fixture, source digest, option methods and availability.",
        {},
        [],
    ),
    tool(
        "get_prediction",
        "Read the latest local edition by default. Use query_history for other dates. Scores are Liverpool first. Percentages are 0 to 100. Missing is unknown.",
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


for spec in TOOLS:
    if spec["name"] in ("get_edition", "get_prediction", "list_score_forecasts"):
        spec["inputSchema"]["properties"]["edition"] = {
            "type": "string",
            "default": "latest",
            "description": "latest, bundled, a source SHA-256, or legacy for the fixed December 26 snapshot",
        }


def call(name, args):
    spec = next((t["inputSchema"] for t in TOOLS if t["name"] == name), None)
    if (
        not spec
        or not isinstance(args, dict)
        or set(args) - set(spec["properties"])
        or set(spec["required"]) - set(args)
    ):
        if spec and isinstance(args, dict):
            missing = set(spec["required"]) - args.keys()
            if missing:
                raise InputError(sorted(missing)[0], "required argument")
            raise InputError("arguments", "only " + ", ".join(spec["properties"]))
        raise ValueError("Invalid tool or arguments")
    for key, v in args.items():
        kind = spec["properties"][key]["type"]
        if (
            type(v)
            is not {"string": str, "integer": int, "object": dict, "boolean": bool}[
                kind
            ]
        ):
            raise InputError(key, kind)
    if name == "ask_question":
        args = dict(args)
        demo = args.pop("demo", False)
        if demo:
            if "inputs" in args:
                raise InputError("inputs", "omit inputs when demo is true")
            args["inputs"] = json.loads((ROOT / "examples/question.json").read_bytes())
        if "inputs" in args:
            inspect("question", args["inputs"])
        try:
            answer = ask(**args)
        except NeedsDocument:
            raise InputError(
                "inputs",
                "a matching Question document, or set demo to true for fictional data",
            ) from None
        if demo:
            answer["fictional_example"] = True
        return answer
    if name == "query_history":
        return history.query(**args)
    if name == "run_inference":
        group = args["family"]
        if group not in FILES:
            raise InputError("family", ", ".join(FILES))
        doc = (
            args["input"]
            if "input" in args
            else json.loads((ROOT / "examples" / (FILES[group] + ".json")).read_bytes())
        )
        quality = inspect(group, doc)
        try:
            result = infer(group, doc)
        except ImportError as exc:
            raise ValueError(
                "Install requirements.txt in the MCP Python environment"
            ) from exc
        return dict(
            family=group,
            family_name=FAMILIES[group],
            fictional_example="input" not in args,
            output=result,
            input_quality=quality,
        )
    if name == "get_prediction":
        if args["metric"] not in METRICS:
            raise InputError("metric", ", ".join(METRICS))
        return lookup(**args)
    if name == "list_score_forecasts":
        return list_scores(**args)
    return edition_info(**args)


def dispatch(method, params):
    if method == "initialize":
        version = params.get("protocolVersion")
        return dict(
            protocolVersion=version if version in PROTOCOLS else PROTOCOLS[0],
            capabilities={"tools": {}},
            serverInfo={"name": "reds-football", "version": VERSION},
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
    except InputError as exc:
        error = dict(
            code="invalid_input",
            field=exc.path,
            expected=exc.expected,
            hint="Correct the field using the matching example and retry.",
        )
    except ValueError as exc:
        error = dict(code="invalid_request", message=str(exc)[:250])
    except (
        OSError,
        KeyError,
        IndexError,
        AttributeError,
        ArithmeticError,
        TypeError,
        RuntimeError,
        RecursionError,
    ):
        error = dict(
            code="unavailable",
            message="Check the input schema, local edition and model checksums.",
        )
    return dict(isError=True, content=[dict(type="text", text=json.dumps(error))])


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
