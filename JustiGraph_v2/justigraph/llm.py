"""Local LLM (vLLM, OpenAI-compatible API on 127.0.0.1). Refuses any non-local endpoint (PhysioNet DUA)."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

LOCAL = {"127.0.0.1", "localhost", "::1"}


class LocalLLM:
    def __init__(self, cfg: dict):
        c = cfg["llm"]
        if urlparse(c["endpoint"]).hostname not in LOCAL:
            raise ValueError(f"Refusing non-local LLM endpoint {c['endpoint']!r}: MIMIC-derived data must not leave "
                             "the server (PhysioNet DUA).")
        self.base = c["endpoint"].rstrip("/")
        self.model, self.temperature = c["model"], c["temperature"]
        self.max_tokens, self.timeout = c["max_tokens"], c["timeout_s"]
        self.schema_ok = True
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post(self, payload):
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.opener.open(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def chat(self, messages, schema=None):
        """messages: list of {"role", "content"}. Returns (text, seconds)."""
        payload = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                   "messages": messages}
        if schema is not None and self.schema_ok:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "narrative", "schema": schema, "strict": True}}
        t0 = time.time()
        try:
            out = self._post(payload)
        except urllib.error.HTTPError as exc:
            if schema is not None and exc.code in (400, 422):
                self.schema_ok = False
                payload.pop("response_format", None)
                out = self._post(payload)
            else:
                raise
        return out["choices"][0]["message"]["content"], time.time() - t0

    def alive(self) -> bool:
        try:
            with self.opener.open(self.base + "/models", timeout=5) as r:
                return r.status == 200
        except Exception:
            return False


class VLLMServer:
    """Starts vLLM on the GPU (127.0.0.1 only) with the existing env-llm and stops it afterwards."""

    def __init__(self, cfg, log, logdir: Path):
        self.c, self.log, self.logdir, self.proc = cfg["llm"], log, logdir, None

    def __enter__(self):
        env_dir = Path(os.path.expanduser(self.c["env"]))
        exe = env_dir / "bin" / "vllm"
        if not exe.exists():
            self.log.warning("vLLM env not found at %s -> narratives skipped. Create it once with "
                             "scripts/start_llm.sh (separate env, open weights, local only).", env_dir)
            return None
        port = urlparse(self.c["endpoint"]).port or 8000
        env = dict(os.environ, HF_HOME=os.path.expanduser(self.c["hf_home"]))
        self.fh = open(self.logdir / "vllm_server.log", "a")
        self.proc = subprocess.Popen([str(exe), "serve", self.c["model"], "--host", "127.0.0.1", "--port", str(port),
                                      "--max-model-len", "8192", "--gpu-memory-utilization", "0.45",
                                      "--served-model-name", self.c["model"]], stdout=self.fh, stderr=subprocess.STDOUT,
                                     env=env)
        self.log.info("vLLM starting (pid %d), waiting up to %ds", self.proc.pid, self.c["startup_wait_s"])
        return self.proc

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.fh.close()
            self.log.info("vLLM stopped")
