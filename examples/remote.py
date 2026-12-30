"""Read public, hosted Ask REDS tools via Streamable HTTP with the standard library."""
import json
import urllib.request
import argparse

ENDPOINT = "https://mcp.redhalflab.com/mcp"


def request(method, params, number=None, protocol=None):
    body = dict(jsonrpc="2.0", method=method, params=params)
    if number is not None:
        body["id"] = number
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "User-Agent": "REDS-Football/1.1.0",
    }
    if protocol:
        headers["MCP-Protocol-Version"] = protocol
    req = urllib.request.Request(
        ENDPOINT, data=json.dumps(body).encode(), headers=headers
    )
    with urllib.request.urlopen(req, timeout=45) as r:
        if number is None:
            return
        payload = json.load(r)
    if payload.get("id") != number or "result" not in payload:
        raise ValueError("Unexpected MCP reply")
    return payload["result"]


def main(tool):
    hello = request(
        "initialize",
        dict(
            protocolVersion="2025-06-18",
            capabilities={},
            clientInfo=dict(name="reds-football", version="1.1.0"),
        ),
        1,
    )
    version = hello["protocolVersion"]
    request("notifications/initialized", {}, protocol=version)
    tools = request("tools/list", {}, 2, version)["tools"]
    if tool not in [x["name"] for x in tools]:
        raise ValueError("Tool unavailable")
    args = {"unit_id": "match/m10"} if tool == "get_reds_answer" else {}
    result = request("tools/call", dict(name=tool, arguments=args), 3, version)
    if result.get("isError"):
        raise ValueError("Tool failed")
    print(result["content"][0]["text"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tool",
        choices=["get_match_brief", "get_reds_answer", "list_reds_questions"],
        default="get_match_brief",
        nargs="?",
    )
    main(parser.parse_args().tool)
