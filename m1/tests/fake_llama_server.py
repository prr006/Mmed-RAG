"""A stand-in for llama-server that speaks its protocol. It has no model.

It answers by a fixed rule, so tests can check what the client sends and records: with
reference records it repeats the first one's text, without them it says "Yes".
"""

from __future__ import annotations

import base64
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def _reply(self, value: object) -> None:
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._reply({"status": "ok"} if self.path == "/health"
                    else {"modalities": {"vision": True}})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self._reply({"tokens": body["content"].split()})
        picture, words = body["messages"][0]["content"]
        assert base64.b64decode(picture["image_url"]["url"].split(",")[1])[:4] == b"\x89PNG"
        found = re.search(r"\[R1\] \(.*?\) (.*)", words["text"])
        answer = found[1] if found else "Yes"
        evidence = "agrees [R1], and so does [R99]" if found else "none"
        return self._reply({
            "choices": [{"finish_reason": "stop", "message": {
                "content": f"Answer: {answer}\nImage: a test picture\nEvidence: {evidence}"}}],
            "usage": {"prompt_tokens": len(words["text"].split()) + 256,
                      "completion_tokens": 9}})

    def log_message(self, *_: object) -> None:
        pass


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
