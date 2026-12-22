#!/usr/bin/env python
"""Fake OpenAI-compatible LLM on 127.0.0.1 for testing step 05 without a GPU. It misbehaves on purpose: some first
drafts cite an unknown ID or nothing, and some prompts never get a correct answer (so that repair() is exercised)."""
import json
import re
import sys
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data": []}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][1]["content"]
        kind = zlib.crc32(user.encode()) % 5
        retry = len(body["messages"]) > 2
        ids = re.findall(r"^(E\d+): (.*)$", user, re.M)
        claims = [{"text": f"The {d.split(':')[0]} supports the estimate.", "evidence_ids": [i]} for i, d in ids]
        if (kind == 0 and not retry) or kind == 1:
            claims.append({"text": "Troponin is normal.", "evidence_ids": ["E99"]})
        elif kind == 2 and not retry:
            claims.append({"text": "Troponin is normal.", "evidence_ids": []})
        elif kind == 3:
            claims = [{"text": "No usable citation.", "evidence_ids": ["E99"]}]
        out = {"choices": [{"message": {"content": json.dumps({"summary": "test", "claims": claims})}}]}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(out).encode())


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8011), H).serve_forever()
