#!/usr/bin/env python
"""Fake OpenAI-compatible LLM on 127.0.0.1 for testing step 05 without a GPU (returns canned JSON)."""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data": []}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][-1]["content"]
        ids = re.findall(r"^(E\d+): (.*)$", user, re.M)[:3]
        claims = [{"text": f"The {d.split(':')[0]} is elevated, supporting a high risk.", "evidence_ids": [i]} for i, d in ids]
        claims.append({"text": "Troponin is normal.", "evidence_ids": []})
        out = {"choices": [{"message": {"content": json.dumps({"summary": "test", "claims": claims})}}]}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(out).encode())


HTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8011), H).serve_forever()
