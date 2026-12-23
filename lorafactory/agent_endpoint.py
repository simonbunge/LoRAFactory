"""Private single-model loopback endpoint for the read-only agent harness."""

import argparse
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from .benchmark import _inference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--engine", default="transformers-local")
    args = parser.parse_args()
    token = os.environ["LORAFACTORY_ENDPOINT_TOKEN"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/generate" or not hmac.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + token
            ):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 1_000_000:
                    raise ValueError("Invalid request length")
                request = json.loads(self.rfile.read(length))
                prompt = request["prompt"]
                count = int(request.get("max_new_tokens", 64))
                if not isinstance(prompt, str) or not 1 <= count <= 256:
                    raise ValueError("Invalid inference parameters")
                body = _inference(
                    args.base, args.adapter, prompt, 0, count, 120, args.engine
                )
                payload = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:
                self.send_error(500, str(exc))

    server = HTTPServer(("127.0.0.1", 0), Handler)
    print(json.dumps({"port": server.server_port}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
