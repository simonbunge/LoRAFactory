"""Thin JSON-RPC stdio adapter for the stateless Streamable HTTP endpoint."""

import argparse
import json
import os
import sys

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    headers = {
        "Authorization": "Bearer " + os.environ["LORAFACTORY_MCP_TOKEN"],
        "Accept": "application/json, text/event-stream",
    }
    with httpx.Client(headers=headers, trust_env=False, timeout=120) as client:
        for line in sys.stdin:
            request = {}
            try:
                request = json.loads(line)
                response = client.post(
                    f"http://127.0.0.1:{args.port}/mcp", json=request
                )
                response.raise_for_status()
                if response.content:
                    print(json.dumps(response.json()), flush=True)
            except (ValueError, httpx.HTTPError) as exc:
                print(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": request.get("id"),
                            "error": {"code": -32603, "message": str(exc)},
                        }
                    ),
                    flush=True,
                )
