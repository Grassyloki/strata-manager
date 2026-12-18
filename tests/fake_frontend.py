"""A stand-in for a Strata / Maya serve/server.py, for the router tests: no GPU, no engine.

Speaks the parts of both control APIs the router uses (--api strata|maya, read from the config's "api" key):
/v1/status or /health, /load or /models/load, /unload or /models/unload, /metrics, and a chat endpoint that
streams a few chunks (slowly when the prompt says "slow", so a test can hold a request in flight).
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--engine")
ap.add_argument("--config")
ap.add_argument("--port", type=int)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--lazy", action="store_true")
ap.add_argument("--offline", action="store_true")
a, _ = ap.parse_known_args()
cfg = json.load(open(a.config))
API = cfg.get("api", "strata")
NAME = cfg.get("model_name", "fake")
KEY = cfg.get("api_key") or ""             # like the real frontends: when set, everything but /health needs it
state = {"loaded": not a.lazy and API == "maya", "busy": 0, "in": 0, "out": 0, "since": time.time(), "loads": 0}
lock = threading.Lock()


def load():
    with lock:
        if not state["loaded"]:
            time.sleep(0.3)
            state["loaded"] = True
            state["loads"] += 1


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, doc):
        data = json.dumps(doc).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        p = self.path.split("?")[0]
        if not KEY or p in ("/health", "/whoami") or self.headers.get("Authorization") == f"Bearer {KEY}":
            return True
        self._json(401, {"error": {"type": "authentication_error", "message": "fake: wrong key"}})
        return False

    def do_GET(self):
        if not self._authorized():
            return
        p = self.path.split("?")[0]
        if p == "/v1/status":
            return self._json(200, {"loaded": state["loaded"], "model": NAME})
        if p == "/health":
            return self._json(200, {"status": "ok", "unloaded": not state["loaded"], "model": NAME})
        if p == "/metrics":
            return self._json(200, {"live": {"state": "busy" if state["busy"] else "idle"},
                                    "totals": {"since": state["since"], "prompt_tokens": state["in"],
                                               "output_tokens": state["out"]},
                                    "fake": {"loads": state["loads"]}})
        if p == "/whoami":
            return self._json(200, {"model": NAME, "host": self.headers.get("Host"),
                                    "xff": self.headers.get("X-Forwarded-For"),
                                    "auth": self.headers.get("Authorization"), "xkey": self.headers.get("x-api-key")})
        self._json(404, {"error": "nf"})

    def do_POST(self):
        if not self._authorized():
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            return
        p = self.path.split("?")[0]
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if p in ("/load", "/models/load"):
            load()
            return self._json(200, {"status": "loaded"})
        if p in ("/unload", "/models/unload"):
            if state["busy"]:
                return self._json(409, {"status": "busy"})
            state["loaded"] = False
            return self._json(200, {"status": "unloaded"})
        if p == "/v1/chat/completions":
            load()
            slow = "slow" in json.dumps(body.get("messages"))
            state["busy"] += 1
            try:
                state["in"] += 10
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for i in range(5):
                        self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
                        self.wfile.flush()
                        state["out"] += 1
                        time.sleep(0.4 if slow else 0.01)
                    # like the real frontends: the last chunk carries usage and llama.cpp timings
                    self.wfile.write(b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,'
                                     b'"prompt_tokens_details":{"cached_tokens":4}},'
                                     b'"timings":{"predicted_per_second":50.0,"prompt_per_second":200.0}}\n\n')
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.close_connection = True
                    return
                if slow:
                    time.sleep(2.0)
                state["out"] += 3
                return self._json(200, {"model": NAME, "choices": [{"message": {"content": "ok"},
                                                                    "finish_reason": "stop"}],
                                        "usage": {"prompt_tokens": 10, "completion_tokens": 3}})
            finally:
                state["busy"] -= 1
        self._json(404, {"error": "nf"})


ThreadingHTTPServer((a.host, a.port), H).serve_forever()
