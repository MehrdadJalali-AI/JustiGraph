#!/usr/bin/env python
"""Fake OpenAI-compatible LLM on 127.0.0.1 for testing step 05 without a GPU. It misbehaves on purpose: some first
drafts have wrong citations, directions or mentions or omit evidence, and some prompts never get a correct answer (so that repair() is exercised)."""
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
        kind = zlib.crc32(user.encode()) % 8
        retry = len(body["messages"]) > 2
        ids = re.findall(r"^(E\d+): (.*)$", user, re.M)
        claims = [{"text": f"The {d.split(':')[0]} is " + (re.search(r"\((very low|low|typical|high|very high) relative", d) or [0, "noted"])[1]
                   + ".", "evidence_ids": [i]} for i, d in ids]
        bad = [None, {"text": "Statin use matters.", "evidence_ids": ["E99"]}, {"text": "This matters.", "evidence_ids": []},
               {"text": "Lipase and d-dimer are elevated.", "evidence_ids": ["E1"]}, "direction", "omit", "hopeless", None][kind]
        if bad == "hopeless":                                        # never becomes correct
            claims = [{"text": "Lipase is high and lactate is low.", "evidence_ids": ["E99"]}]
        elif not retry and bad == "direction":
            for c in claims:
                c["text"] = c["text"].replace("high", "LOW").replace("typical", "high").replace("LOW", "low")
        elif not retry and bad == "omit":
            claims = claims[: max(1, len(claims) // 2)]
        elif not retry and bad:
            claims.append(bad)
        out = {"choices": [{"message": {"content": json.dumps({"summary": "test", "claims": claims})}}]}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(out).encode())


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8011), H).serve_forever()
