#!/usr/bin/env python3
"""
strata_router.py -- one owner for the GPUs, many model servers.

DeepSeek-V4.1 (strata-dsv41), GLM-5.3 (Project Maya) and Qwen3.8-Flash-Next
(Strata 0.2.20) each need both V100s, so at most one can be loaded. This
service owns every public port and decides which model holds the GPUs:

  :10100            the router port: the request's "model" picks the server
  :10105 :10120 ... one port per model, exactly as before (any "model" name)

Behind it every model's own OpenAI-compatible frontend (its serve/server.py)
listens on 127.0.0.1 only. A request for a model that is not loaded waits
while the router unloads the current owner (after its running turn), waits
for the GPUs to be free -- Unsloth Studio may hold them; it is waited for,
never killed -- and loads the wanted model. After `idle_unload_s` without a
request the owner is unloaded so the GPUs are free for others.

Fairness: while another model waits, the owner keeps taking new requests for
`swap_grace_s` after it was loaded, then drains and hands over. A pinned
model (keepalive) is never unloaded or swapped out; requests for other
models get 503 while it is pinned.

Runs as the `strata` account (systemd unit strata-router.service, installed
by `strata_manager.py router install`). The control API under /router/ on
the router port answers loopback clients holding the control token only;
strata_manager.py is its client. Standard library only.
"""
from __future__ import annotations

import argparse
import collections
import html
import http.client
import http.server
import json
import os
import pwd
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import traceback
from urllib.parse import parse_qs, unquote, urlsplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strata_registry as sr  # noqa: E402

VERSION = sr.VERSION

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
              "trailers", "transfer-encoding", "upgrade", "proxy-connection"}
# POSTs that never need the model loaded.
NONLOAD_POST = {"/settings", "/config", "/v1/strata/cancel", "/api/show", "/api/pull", "/api/pull/cancel",
                "/api/delete", "/api/context", "/v1/messages/count_tokens"}   # never worth a GPU swap
UNLOAD_POST = {"/unload", "/v1/unload", "/models/unload"}
LOAD_POST = {"/load", "/v1/load", "/models/load"}
# Maya downloads or deletes models on these and trusts loopback callers without a key. Through the
# proxy every caller is loopback, so without a key the router keeps them to callers that really are.
LOOPBACK_ONLY_POST = {"/api/pull", "/api/pull/cancel", "/api/delete"}
# With a key, GET/HEAD of anything else (the frontends' web chat pages and files) needs none: the
# frontends check the same key on their own API, as the web chat sends it.
API_PREFIXES = ("/v1", "/api", "/models", "/metrics", "/router", "/tool-media")
PUBLIC_PATHS = {"/health", "/v1/health"}
# The router's own calls to the frontends carry the backend key once the frontends have one.
BACKEND_HEADERS: dict[str, str] = {}
CLIENT_AUTH_HEADERS = ("authorization", "x-api-key")
# Read-only router endpoints: open to loopback, a client key from elsewhere (the rest of /router/ is control).
ROUTER_READ = {"/router/status", "/router/metrics"}
# The model requests counted per client and in /router/metrics (path suffix -> endpoint tag).
GEN_ENDPOINTS = (("/chat/completions", "chat"), ("/completions", "completions"), ("/messages", "messages"),
                 ("/responses", "responses"), ("/embeddings", "embeddings"), ("/api/chat", "ollama_chat"),
                 ("/api/generate", "ollama_generate"), ("/completion", "completion"))
ANON_ID, ANON_NAME = "-", "anonymous"   # the one client when the router runs without keys

_log_lock = threading.Lock()


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with _log_lock:
        print(line, file=sys.stderr, flush=True)
        try:
            with open(sr.ROUTER_LOG, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass


class BodyTooLarge(Exception):
    pass


class Busy(Exception):
    def __init__(self, msg: str, retry_after: int = 30, status: int = 503):
        super().__init__(msg)
        self.retry_after = retry_after
        self.status = status


def _boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return ""


# =============================================================================
# GPU + PROCESS HELPERS
# =============================================================================
def query_gpus() -> dict[int, dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,uuid",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    gpus = {}
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        try:
            gpus[int(p[0])] = {"used_mb": int(p[1]), "total_mb": int(p[2]), "uuid": p[3]}
        except (ValueError, IndexError):
            continue
    return gpus


def gpu_holders() -> list[dict]:
    """Compute processes on the GPUs: pid, gpu index, MiB, command line."""
    gpus = query_gpus()
    by_uuid = {g["uuid"]: i for i, g in gpus.items()}
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    res = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 3:
            continue
        try:
            pid = int(p[1])
        except ValueError:
            continue
        try:
            mb = int(p[2])
        except ValueError:
            mb = None
        res.append({"gpu": by_uuid.get(p[0]), "pid": pid, "mb": mb, "cmd": _cmdline(pid)})
    return res


def _cmdline(pid: int, limit: int | None = 200) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:limit]
    except OSError:
        return "?"


def _children_map() -> dict[int, list[int]]:
    kids: dict[int, list[int]] = {}
    for e in os.listdir("/proc"):
        if not e.isdigit():
            continue
        try:
            with open(f"/proc/{e}/stat") as f:
                ppid = int(f.read().rpartition(")")[2].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(e))
    return kids


def descendants(pid: int) -> set[int]:
    kids = _children_map()
    out, todo = set(), [pid]
    while todo:
        p = todo.pop()
        if p not in out:
            out.add(p)
            todo.extend(kids.get(p, []))
    return out


def pids_listening(port: int) -> list[int]:
    try:
        out = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    pids = set()
    for tok in out.replace(",", " ").split():
        if tok.startswith("pid="):
            try:
                pids.add(int(tok[4:]))
            except ValueError:
                pass
    return sorted(pids)


def kill_tree(pid: int, timeout: float = 30.0) -> None:
    """SIGTERM the frontend (it stops its engine), then SIGKILL whatever is left of the tree."""
    tree = descendants(pid)
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        alive = [p for p in tree if _alive(p)]
        if not alive:
            return
        time.sleep(0.5)
    for p in tree | descendants(pid):
        try:
            os.kill(p, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rpartition(")")[2].split()[0] != "Z"
    except (OSError, IndexError):
        return False


# =============================================================================
# BACKEND HTTP
# =============================================================================
def bhttp(port: int, method: str, path: str, body: dict | None = None, timeout: float = 10.0,
          host: str = "127.0.0.1") -> tuple[int, dict]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        data = json.dumps(body if body is not None else {}).encode() if method == "POST" else None
        headers = {"Content-Type": "application/json", "Host": f"127.0.0.1:{port}", **BACKEND_HEADERS}
        conn.request(method, path, body=data, headers=headers)
        r = conn.getresponse()
        raw = r.read()
        try:
            doc = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            doc = {"raw": raw[:500].decode(errors="replace")}
        return r.status, doc if isinstance(doc, dict) else {"value": doc}
    finally:
        conn.close()


# =============================================================================
# CLIENT KEYS
# =============================================================================
class ClientKeys:
    """The clients' API keys (api_keys.json), re-read whenever the file changes, and what each is used for.

    The frontends never see these: they get the backend key, and the router swaps a client's valid key for it.
    So adding or revoking a key takes effect on the next request, without a restart."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.lock = threading.Lock()
        self.sig = None
        self.keys: list[tuple[bytes, str, dict]] = []     # (key, id, entry)
        usage = sr.read_json(sr.KEY_USAGE_FILE, {}) or {}
        self.usage: dict[str, dict] = usage if isinstance(usage, dict) else {}
        self.inflight: dict[str, int] = {}
        self.dirty = False
        if enabled:
            sr.ensure_api_keys()
            self.refresh(force=True)

    def _sig(self):
        try:
            st = os.stat(sr.API_KEYS_FILE)
            return st.st_mtime_ns, st.st_size, st.st_ino
        except OSError:
            return None

    def refresh(self, force: bool = False) -> None:
        sig = self._sig()
        if sig is None and self.keys:
            return                                    # mid-replace or deleted: keep the last known keys
        if not force and sig == self.sig:
            return
        try:
            entries = sr.load_api_keys()
        except (OSError, ValueError) as e:
            log(f"api keys: can't read {sr.API_KEYS_FILE}: {e}; keeping the last known keys")
            return
        with self.lock:
            self.keys = [(e["key"].encode(), sr.key_id(e["key"]), e) for e in entries]
            self.sig = sig
        log(f"api keys: {len(entries)} ({', '.join(e['name'] for e in entries) or 'none: every request is refused'})")

    def match(self, given: str, ip: str) -> tuple[str, dict] | None:
        """(key id, entry) of the client's key, counting the request against it; None when it is no key."""
        if not given:
            return None
        self.refresh()
        g = given.encode()
        with self.lock:
            for k, kid, e in self.keys:
                if secrets.compare_digest(g, k):
                    u = self.usage.setdefault(kid, {"requests": 0})
                    u["requests"] = int(u.get("requests", 0)) + 1
                    u["last_used"] = int(time.time())
                    u["last_ip"] = ip
                    u["name"] = e["name"]
                    self.dirty = True
                    return kid, e
        return None

    # A model request's life, per client: in flight now, then its answer's tokens. Without keys every request
    # is the one client ANON (its requests are counted here, as match() never sees them).
    def begin(self, kid: str) -> None:
        with self.lock:
            self.inflight[kid] = self.inflight.get(kid, 0) + 1

    def end(self, kid: str, name: str, model: str, ip: str, status: int, usage: dict) -> None:
        tin, tout, cached = (int(usage.get(f) or 0) for f in ("in", "out", "cached"))
        with self.lock:
            n = self.inflight.get(kid, 0) - 1
            if n > 0:
                self.inflight[kid] = n
            else:
                self.inflight.pop(kid, None)
            u = self.usage.setdefault(kid, {"requests": 0})
            u["name"] = name
            if kid == ANON_ID:
                u["requests"] = int(u.get("requests", 0)) + 1
                u["last_used"], u["last_ip"] = int(time.time()), ip
            per_model = u.get("models")
            if not isinstance(per_model, dict):
                per_model = u["models"] = {}
            for d in (u, per_model.setdefault(model, {})):
                d["answers"] = int(d.get("answers", 0)) + 1
                if status >= 400:
                    d["errors"] = int(d.get("errors", 0)) + 1
                d["in"] = int(d.get("in", 0)) + tin
                d["out"] = int(d.get("out", 0)) + tout
                d["cached"] = int(d.get("cached", 0)) + cached
            self.dirty = True

    def clients(self) -> list[dict]:
        """Every client ever seen (revoked keys too: their counters stay), with what it has in flight now."""
        self.refresh()
        with self.lock:
            names = {kid: e["name"] for _, kid, e in self.keys}
            out = []
            for kid, u in self.usage.items():
                if not isinstance(u, dict):
                    continue
                out.append({"id": kid, "name": names.get(kid) or u.get("name") or kid,
                            "active": kid in names or kid == ANON_ID, "inflight": self.inflight.get(kid, 0),
                            **{f: u.get(f) for f in ("requests", "answers", "errors", "in", "out", "cached",
                                                     "last_used")},
                            "models": {m: dict(v) for m, v in (u.get("models") or {}).items()
                                       if isinstance(v, dict)}})
            return out

    def save(self) -> None:
        with self.lock:
            if not self.dirty:
                return
            doc, self.dirty = dict(self.usage), False
        try:
            sr.write_json(sr.KEY_USAGE_FILE, doc, 0o600)
        except OSError as e:
            log(f"api keys: can't save usage: {e}")

    def summary(self) -> list[dict]:
        self.refresh()
        with self.lock:
            return [{"id": kid, "name": e["name"], "created": e.get("created", ""),
                     "inflight": self.inflight.get(kid, 0),
                     **{f: self.usage.get(kid, {}).get(f) for f in ("requests", "last_used", "last_ip",
                                                                    "in", "out", "cached")}}
                    for _, kid, e in self.keys]


# =============================================================================
# TOKENS
# =============================================================================
_TOK_HOUR, _TOK_DAY = 3600, 86400
_TOK_HOUR_KEEP, _TOK_DAY_KEEP = 30 * _TOK_DAY, 366 * _TOK_DAY


class TokenBook:
    """All-time and hourly token counts per model, banked from the frontends' /metrics totals.

    A frontend's totals start at zero with its process, so a new pid (or a new `since`)
    banks the whole counter and the same one banks the difference."""

    def __init__(self):
        self.lock = threading.Lock()
        doc = sr.read_json(sr.TOKENS_FILE, {}) or {}
        for k in ("models", "hours", "days"):
            if not isinstance(doc.get(k), dict):
                doc[k] = {}
        self.doc = doc
        self.dirty = False

    def sample(self, key: str, pid: int, totals: dict) -> None:
        try:
            t_in = int(totals.get("prompt_tokens") or totals.get("input_tokens") or 0)
            t_out = int(totals.get("output_tokens") or totals.get("completion_tokens") or 0)
        except (TypeError, ValueError):
            return
        ident = f"{pid}:{totals.get('since', '')}"
        with self.lock:
            rec = self.doc["models"].setdefault(key, {"in": 0, "out": 0})
            if rec.get("ident") == ident:
                d_in, d_out = t_in - int(rec.get("run_in", 0)), t_out - int(rec.get("run_out", 0))
                if d_in < 0 or d_out < 0:          # counters went backwards: a new run after all
                    d_in, d_out = t_in, t_out
            else:
                d_in, d_out = t_in, t_out
            rec.update(ident=ident, run_in=t_in, run_out=t_out)
            if d_in or d_out:
                rec["in"] = int(rec.get("in", 0)) + d_in
                rec["out"] = int(rec.get("out", 0)) + d_out
                rec["last"] = int(time.time())
                hk = str(int(time.time() // _TOK_HOUR))
                h = self.doc["hours"].get(hk) or [0, 0]
                self.doc["hours"][hk] = [int(h[0]) + d_in, int(h[1]) + d_out]
                self._rollup()
                self.dirty = True

    def _rollup(self) -> None:
        now = time.time()
        hours, days = self.doc["hours"], self.doc["days"]
        for k in list(hours):
            try:
                start = int(k) * _TOK_HOUR
            except ValueError:
                del hours[k]
                continue
            if now - start >= _TOK_HOUR_KEEP:
                v = hours.pop(k)
                dk = str(start // _TOK_DAY)
                d = days.get(dk) or [0, 0]
                days[dk] = [int(d[0]) + int(v[0]), int(d[1]) + int(v[1])]
        for k in list(days):
            try:
                if now - int(k) * _TOK_DAY >= _TOK_DAY_KEEP:
                    del days[k]
            except ValueError:
                del days[k]

    def save(self) -> None:
        with self.lock:
            if not self.dirty:
                return
            try:
                sr.write_json(sr.TOKENS_FILE, self.doc)
                self.dirty = False
            except OSError as e:
                log(f"tokens: cannot save: {e}")

    def summary(self) -> dict:
        now = time.time()
        with self.lock:
            out = {"models": {k: {"in": v.get("in", 0), "out": v.get("out", 0),
                                  "run_in": v.get("run_in", 0), "run_out": v.get("run_out", 0),
                                  "last": v.get("last")}
                              for k, v in self.doc["models"].items()},
                   "windows": {}}
            for label, secs in (("1h", 3600), ("24h", _TOK_DAY), ("7d", 7 * _TOK_DAY),
                                ("30d", 30 * _TOK_DAY), ("365d", 365 * _TOK_DAY)):
                tin = tout = 0
                for k, v in self.doc["hours"].items():
                    if now - int(k) * _TOK_HOUR < secs:
                        tin += int(v[0]); tout += int(v[1])
                for k, v in self.doc["days"].items():
                    if now - int(k) * _TOK_DAY < secs:
                        tin += int(v[0]); tout += int(v[1])
                out["windows"][label] = [tin, tout]
            out["all"] = [sum(int(v.get("in", 0)) for v in self.doc["models"].values()),
                          sum(int(v.get("out", 0)) for v in self.doc["models"].values())]
        return out


# =============================================================================
# METRICS (/router/metrics: InfluxDB line protocol, for Telegraf's inputs.http)
# =============================================================================
def gen_endpoint(path: str) -> str | None:
    """The endpoint tag of a model request's path, or None for anything else."""
    for suffix, name in GEN_ENDPOINTS:
        if path.endswith(suffix) and not path.endswith("/count_tokens"):
            return name
    return None


class UsageSniffer:
    """The token usage of an answer, read as it passes through the proxy: one JSON body, or the lines of an
    SSE / NDJSON stream that mention usage or timings (the rest are not parsed).

    Gives {"in", "out", "cached"} (in: the whole prompt, cached part included) plus, when the frontend sends
    llama.cpp `timings`, decode_tok_s / prefill_tok_s / prompt_ms / decode_ms. Reads OpenAI chat and
    completions, Anthropic messages, OpenAI responses and Ollama shapes; counts only grow (the largest seen)."""
    MAX = 8 << 20                   # a JSON body or one stream line past this is not read
    _MARKS = (b'"usage"', b'"timings"', b'"eval_count"')

    def __init__(self, content_type: str | None, encoding: str | None = None):
        ct = (content_type or "").split(";")[0].strip().lower()
        self.mode = None
        if not encoding or encoding.lower() == "identity":
            if ct in ("text/event-stream", "application/x-ndjson", "application/jsonl", "application/ndjson"):
                self.mode = "lines"
            elif ct.endswith("json"):
                self.mode = "json"
        self.buf = bytearray()
        self.skip = False           # inside an over-long line: drop until its end
        self.u: dict = {}

    def feed(self, data: bytes) -> None:
        if self.mode is None or not data:
            return
        if self.mode == "json":
            if len(self.buf) + len(data) > self.MAX:
                self.mode, self.buf = None, bytearray()
            else:
                self.buf += data
            return
        start = 0
        while True:
            i = data.find(b"\n", start)
            if i < 0:
                break
            if not self.skip and len(self.buf) + (i - start) <= self.MAX:
                self.buf += data[start:i]
                self._line(bytes(self.buf))
            self.buf.clear()
            self.skip = False
            start = i + 1
        if not self.skip:
            self.buf += data[start:]
            if len(self.buf) > self.MAX:
                self.buf.clear()
                self.skip = True

    def finish(self) -> dict:
        if self.mode == "json":
            try:
                self._doc(json.loads(bytes(self.buf)))
            except ValueError:
                pass
        elif self.mode == "lines" and not self.skip:
            self._line(bytes(self.buf))
        self.buf = bytearray()
        return self.u

    def _line(self, line: bytes) -> None:
        if not any(m in line for m in self._MARKS):
            return
        line = line.strip()
        if line.startswith(b"data:"):
            line = line[5:].strip()
        try:
            self._doc(json.loads(line))
        except ValueError:
            pass

    def _max(self, field: str, v) -> None:
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
            self.u[field] = max(int(v), self.u.get(field, 0))

    def _rate(self, field: str, v) -> None:
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 and v == v and v != float("inf"):
            self.u[field] = float(v)

    def _doc(self, doc) -> None:
        if not isinstance(doc, dict):
            return
        for holder in (doc, doc.get("message"), doc.get("response")):     # Anthropic message_start, responses
            if isinstance(holder, dict) and isinstance(holder.get("usage"), dict):
                self._usage(holder["usage"])
        t = doc.get("timings")
        if isinstance(t, dict):
            self._rate("decode_tok_s", t.get("predicted_per_second"))
            self._rate("prefill_tok_s", t.get("prompt_per_second"))
            self._rate("prompt_ms", t.get("prompt_ms"))
            self._rate("decode_ms", t.get("predicted_ms"))
        if "eval_count" in doc or "prompt_eval_count" in doc:               # Ollama's final line
            self._max("in", doc.get("prompt_eval_count"))
            self._max("out", doc.get("eval_count"))
            ns = doc.get("eval_duration")
            if isinstance(ns, (int, float)) and ns > 0 and isinstance(doc.get("eval_count"), int):
                self._rate("decode_tok_s", doc["eval_count"] * 1e9 / ns)

    def _usage(self, u: dict) -> None:
        def num(v):
            return v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0
        if "cache_read_input_tokens" in u or "cache_creation_input_tokens" in u:
            # Anthropic: input_tokens is only the uncached part
            read = num(u.get("cache_read_input_tokens"))
            self._max("in", num(u.get("input_tokens")) + read + num(u.get("cache_creation_input_tokens")))
            self._max("cached", read)
        else:
            self._max("in", u.get("prompt_tokens", u.get("input_tokens")))
            det = u.get("prompt_tokens_details") or u.get("input_tokens_details")
            if isinstance(det, dict):
                self._max("cached", det.get("cached_tokens"))
        self._max("out", u.get("completion_tokens", u.get("output_tokens")))


def _lp_esc(s: str, chars: str) -> str:
    s = s.replace("\\", "\\\\").replace("\n", " ")
    for c in chars:
        s = s.replace(c, "\\" + c)
    return s


def lp_line(measurement: str, tags: dict, fields: dict, ts_ns: int | None = None) -> str | None:
    """One InfluxDB line-protocol line. Field types are fixed by the Python value (int -> integer, float ->
    float, bool -> boolean, str -> string), so a field must always be given the same type. None values and
    empty tags are left out; a line without fields is None."""
    fs = []
    for k, v in fields.items():
        if v is None:
            continue
        key = _lp_esc(k, ", =")
        if isinstance(v, bool):
            fs.append(f"{key}={'true' if v else 'false'}")
        elif isinstance(v, int):
            fs.append(f"{key}={v}i")
        elif isinstance(v, float):
            if v != v or v in (float("inf"), float("-inf")):
                continue
            fs.append(f"{key}={v!r}")
        else:
            fs.append(f'{key}="' + str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"')
    if not fs:
        return None
    head = _lp_esc(measurement, ", ")
    for k in sorted(tags):
        v = tags[k]
        if v is None or v == "":
            continue
        head += f",{_lp_esc(str(k), ', =')}={_lp_esc(str(v), ', =')}"
    return f"{head} {','.join(fs)}" + (f" {ts_ns}" if ts_ns is not None else "")


def _f(v) -> float | None:
    """A number as a float (Influx keeps one type per field; the frontends send 0 and 12.5 alike)."""
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _i(v) -> int | None:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class ExpertLog:
    """How much of a MoE model's experts the engine holds in VRAM, and how often the cache there had the expert
    a token needed. The engines only log it, so this follows the engine log: from where it ended when the
    frontend started, forgetting what it knew at every engine start in it."""
    _START = re.compile(r"\] \S+ \S+ engine started: |\[maya\] starting the engine")
    # Strata: the first GPU's cache alone, and with the second GPU's share (which then is the model's)
    _SLOTS = re.compile(r"expert cache \((\d+) of (\d+) slots, ")
    _PEER = re.compile(r"with the primary's \d+ that is (\d+) of (\d+) on the GPUs")
    # DeepSeek (Strata and Maya), a line per GPU. Under tensor parallel N each holds 1/N of every expert.
    _DS4 = re.compile(r"ds4: (CUDA\d+) layers (?:.*?\(tensor parallel (\d+),)?.*?\((\d+) of (\d+) in VRAM\)")
    # Maya GLM, two lines per GPU: the slots of its pool, and all the experts of its layers
    _GLM_POOL = re.compile(r"glm fast: (CUDA\d+) layers .* expert pool .*\((\d+) total\)")
    _GLM_ALL = re.compile(r"glm fast: (CUDA\d+) tiers warm: (\d+) experts")
    _HITS = re.compile(r"decode expert cache hit rate: ([\d.]+)% \((\d+) hits / (\d+) lookups\)")
    _HIT_PCT = re.compile(r"\[maya\] done: .*expert cache ([\d.]+)% hit")

    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()        # two scrapes at once
        self.buf = b""
        self._forget()
        try:
            self.pos = os.path.getsize(path)
        except OSError:
            self.pos = 0

    def _forget(self) -> None:
        self.slots: tuple[int, int] | None = None
        self.peer: tuple[int, int] | None = None
        self.ds4: dict[str, tuple[int, int, int]] = {}
        self.glm_pool: dict[str, int] = {}
        self.glm_all: dict[str, int] = {}
        self.hit: dict = {}

    def fields(self) -> dict:
        """The strata_experts fields, after reading what the engine logged since the last call. Empty: nothing
        known (not a MoE model, or an engine that logs none of it)."""
        with self.lock:
            self._read()
            held = self._held()
            out = dict(self.hit)
            if held and held[1]:
                out.update(experts_resident=held[0], experts_total=held[1],
                           experts_vram_pct=round(100 * held[0] / held[1], 2))
            return out

    def _held(self) -> tuple[int, int] | None:
        """(experts in VRAM, experts of the model), over all GPUs."""
        if self.ds4:
            n = max(tp for tp, _, _ in self.ds4.values())
            return (round(sum(x[1] for x in self.ds4.values()) / n), round(sum(x[2] for x in self.ds4.values()) / n))
        if self.glm_pool and self.glm_pool.keys() == self.glm_all.keys():
            return sum(self.glm_pool.values()), sum(self.glm_all.values())
        return self.peer or self.slots

    def _read(self) -> None:
        try:
            with open(self.path, "rb") as f:
                if os.fstat(f.fileno()).st_size < self.pos:     # truncated, or a new file
                    self.pos, self.buf = 0, b""
                f.seek(self.pos)
                while data := f.read(1 << 20):
                    self.pos += len(data)
                    *lines, self.buf = (self.buf + data).split(b"\n")
                    for ln in lines:
                        if b"expert" in ln or b"engine" in ln:
                            self._line(ln.decode(errors="replace"))
        except OSError:
            pass

    def _line(self, ln: str) -> None:
        if self._START.search(ln):
            self._forget()
        elif m := self._HITS.search(ln):
            self.hit = {"expert_hit_pct": float(m[1]), "expert_hits": int(m[2]), "expert_lookups": int(m[3])}
        elif m := self._HIT_PCT.search(ln):
            self.hit = {"expert_hit_pct": float(m[1])}
        elif m := self._PEER.search(ln):
            self.peer = int(m[1]), int(m[2])
        elif m := self._SLOTS.search(ln):
            self.slots = int(m[1]), int(m[2])
        elif m := self._DS4.search(ln):
            self.ds4[m[1]] = int(m[2] or 1), int(m[3]), int(m[4])
        elif m := self._GLM_POOL.search(ln):
            self.glm_pool[m[1]] = int(m[2])
        elif m := self._GLM_ALL.search(ln):
            self.glm_all[m[1]] = int(m[2])


# =============================================================================
# BACKENDS
# =============================================================================
class _Waiter:
    """A request waiting for its model: since when, and the profile it named (None: the model's own profile)."""
    __slots__ = ("since", "profile")

    def __init__(self, profile: str | None):
        self.since, self.profile = time.monotonic(), profile


class Backend:
    def __init__(self, key: str):
        self.key = key
        self.enabled = False
        self.profile = ""
        self.pinned = False
        self.proc: subprocess.Popen | None = None
        self.proc_profile = ""
        self.proc_started = 0.0
        self.inflight = 0
        self.waiters: list[_Waiter] = []
        self.last_used = time.time()
        self.loaded_since = 0.0
        self.state = "off"
        self.note = ""
        self.error = ""
        self.fail_until = 0.0
        self.fail_profile = ""           # the profile whose load failed (refused until fail_until)
        self.respawn_at = 0.0
        self.respawn_delay = 5.0
        self.last_exit: int | None = None
        self.listeners: dict[str | None, ProxyServer] = {}   # None: the model's port; else that profile's own
        self.listen_error = ""
        self.live: dict = {}
        self.spawned_parallel: int | None = None
        self.last_metrics = 0.0
        self.engine_totals: dict = {}    # the frontend's own /metrics totals (since its start)
        self.gpus_hw: list[dict] = []    # its hardware snapshot: per-GPU PCIe traffic (nvidia-smi has none)
        self.experts: ExpertLog | None = None   # what its engine logs about the experts in VRAM
        self.requests = 0
        self.plock = threading.RLock()   # one start/stop of this frontend at a time


class Router:
    def __init__(self, boot: bool):
        self.cv = threading.Condition(threading.Lock())
        self.reg = sr.load_registry()
        self.rs = sr.router_settings(self.reg)
        self.backends: dict[str, Backend] = {k: Backend(k) for k in self.reg["models"]}
        self.owner: Backend | None = None
        self.owner_since = 0.0
        self.swapping: str | None = None
        self.hold_until = 0.0
        self.hold_reason = ""
        self.started = time.time()
        self.stop_evt = threading.Event()
        self.tokens = TokenBook()
        self.token = self._control_token()
        self.ctx_cache: dict[tuple[str, str], int | None] = {}   # (model, profile) -> --max-context
        self.label_cache: dict[tuple[str, str], tuple[str, str]] = {}
        need_key = bool(self.rs.get("require_api_key", True))
        self.keys = ClientKeys(need_key)
        # Finished model requests (one dict each), newest last: /router/metrics sends those of its window.
        self.events: collections.deque[dict] = collections.deque(maxlen=5000)
        self.backend_key = sr.backend_key() if need_key else ""
        BACKEND_HEADERS.clear()
        if self.backend_key:
            BACKEND_HEADERS["Authorization"] = f"Bearer {self.backend_key}"
        self.main_server: ProxyServer | None = None
        self.uid = os.geteuid()
        self._restore(boot)

    # ---------------------------------------------------------------- setup
    def _control_token(self) -> str:
        try:
            with open(sr.CONTROL_TOKEN_FILE) as f:
                tok = f.read().strip()
            if tok:
                return tok
        except OSError:
            pass
        tok = secrets.token_urlsafe(24)
        os.makedirs(sr.MGR_DIR, exist_ok=True)
        fd = os.open(sr.CONTROL_TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(tok + "\n")
        return tok

    def _restore(self, boot: bool) -> None:
        state = sr.read_json(sr.STATE_FILE, {}) or {}
        fresh_boot = boot and state.get("boot_id") != _boot_id()
        groups = sr.load_groups()
        models = self.reg["models"]
        if fresh_boot and groups["boot"] and str(groups["boot"]) in groups["slots"]:
            slot = groups["slots"][str(groups["boot"])]
            log(f"boot: group slot {groups['boot']} ({slot.get('name') or 'unnamed'})")
            for mem in slot.get("members", []):
                b = self.backends.get(mem.get("model"))
                if not b:
                    log(f"boot: group member {mem.get('model')!r} is not in the registry; skipped")
                    continue
                b.enabled = True
                prof = mem.get("profile") or models[b.key]["default_profile"]
                b.profile = prof if prof in models[b.key]["profiles"] else models[b.key]["default_profile"]
                b.pinned = bool(mem.get("pinned"))
            self._boot_preload = [m.get("model") for m in slot.get("members", []) if m.get("preload")]
        elif state.get("models"):
            for k, s in state["models"].items():
                b = self.backends.get(k)
                if not b:
                    continue
                b.enabled = bool(s.get("enabled"))
                p = s.get("profile")
                b.profile = p if p in models[k]["profiles"] else models[k]["default_profile"]
                b.pinned = bool(s.get("pinned"))
            if not fresh_boot and state.get("hold_until", 0) > time.time():
                self.hold_until, self.hold_reason = state["hold_until"], state.get("hold_reason", "")
            self._boot_preload = []
        else:
            for k, b in self.backends.items():
                b.enabled = True
            self._boot_preload = []
        for k, b in self.backends.items():
            if not b.profile:
                b.profile = models[k]["default_profile"]
            b.state = "down" if b.enabled else "off"

    def save_state(self) -> None:
        doc = {"boot_id": _boot_id(), "saved": int(time.time()),
               "hold_until": self.hold_until, "hold_reason": self.hold_reason,
               "models": {k: {"enabled": b.enabled, "profile": b.profile, "pinned": b.pinned}
                          for k, b in self.backends.items()}}
        try:
            sr.write_json(sr.STATE_FILE, doc)
        except OSError as e:
            log(f"state: cannot save: {e}")

    def model(self, b: Backend) -> dict:
        return self.reg["models"][b.key]

    def engine(self, b: Backend) -> dict:
        return self.reg["engines"][self.model(b)["engine"]]

    def api(self, b: Backend) -> str:
        return self.engine(b).get("api", "strata")

    def lazy(self, b: Backend) -> bool:
        return self.api(b) == "strata"

    def run_profile(self, b: Backend) -> str:
        """The profile b's frontend runs (its own profile when none runs, or the one it ran is gone)."""
        p = b.proc_profile if self.proc_alive(b) else ""
        return p if p in self.model(b)["profiles"] else b.profile

    def idle_unload_s(self, b: Backend) -> float:
        return sr.idle_unload_for(self.reg, b.key, self.run_profile(b))

    def ports(self, b: Backend) -> dict[str | None, int]:
        """b's public ports: None for the model's own, and each profile that has a port of its own."""
        m = self.model(b)
        return {None: int(m["port"]), **{pn: int(p["port"]) for pn, p in m["profiles"].items() if p.get("port")}}

    # ---------------------------------------------------------------- listeners
    def start_listeners(self) -> None:
        host, port = self.rs["host"], int(self.rs["port"])
        self.main_server = ProxyServer((host, port), self, None)
        threading.Thread(target=self.main_server.serve_forever, daemon=True, name="router-port").start()
        log(f"router port {host}:{port}")
        for b in self.backends.values():
            if b.enabled:
                self.open_listener(b)

    def open_listener(self, b: Backend) -> bool:
        """Open b's ports that are not open yet (the model's, and its profiles' own); False if one failed."""
        errs = []
        for prof, port in self.ports(b).items():
            if prof in b.listeners:
                continue
            try:
                srv = ProxyServer((self.rs["host"], port), self, b, prof)
            except OSError as e:
                errs.append(f":{port} {e}")
                continue
            b.listeners[prof] = srv
            threading.Thread(target=srv.serve_forever, daemon=True, name=f"port-{port}").start()
            log(f"{b.key}: listening on {self.rs['host']}:{port}" + (f" (profile {prof})" if prof else ""))
        err = "; ".join(errs)
        if err and err != b.listen_error:
            log(f"{b.key}: cannot listen on {err} (retrying)")
        b.listen_error = err
        return not err

    def close_listener(self, b: Backend, prof: str | None = ..., /) -> None:
        """Close all of b's ports, or the one of `prof` (None: the model's own)."""
        for p in list(b.listeners) if prof is ... else [prof]:
            srv = b.listeners.pop(p, None)
            if srv:
                threading.Thread(target=lambda s=srv: (s.shutdown(), s.server_close()), daemon=True).start()

    # ---------------------------------------------------------------- processes
    def proc_alive(self, b: Backend) -> bool:
        return b.proc is not None and b.proc.poll() is None

    def spawn(self, b: Backend, profile: str | None = None) -> None:
        """Start the model's frontend under `profile` (default: its own), not loading it for a lazy engine."""
        prof = profile or b.profile
        m, e = self.model(b), self.engine(b)
        port = int(m["backend_port"])
        for pid in pids_listening(port):          # a frontend left behind by an earlier router
            cmd = _cmdline(pid, None)
            if sr.RUN_DIR in cmd:
                log(f"{b.key}: stopping a stale frontend on :{port} (pid {pid})")
                kill_tree(pid, 20)
            else:
                raise Busy(f"backend port {port} is held by pid {pid} ({cmd[:80]})", 60)
        cfg = sr.build_run_config(b.key, m, prof, self.rs["allowed_hosts"], self.backend_key, reg=self.reg)
        self.note_context(b, cfg, prof)          # a base config edited since: this start reports the new one
        b.spawned_parallel = self.parallel_of(b, prof)   # what it runs with (a registry edit applies at its restart)
        path = sr.run_config_path(b.key)
        sr.write_json(path, cfg, 0o600)          # it holds the API key
        argv = sr.frontend_argv(self.reg, b.key, prof, path)
        env = sr.frontend_env(self.reg, b.key)
        logp = sr.frontend_log_path(b.key)
        _rotate(logp)
        logf = open(logp, "a", buffering=1)
        logf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {b.key} profile {prof} ===\n"
                   f"$ {' '.join(argv)}\n\n")
        kw = {}
        if self.uid == 0 and sr.RUN_USER != "root":   # run by hand as root: still serve as the service account
            pw = pwd.getpwnam(sr.RUN_USER)
            kw = {"user": pw.pw_uid, "group": pw.pw_gid, "extra_groups": [pw.pw_gid]}
        b.experts = ExpertLog(sr.engine_log_path(b.key))      # from here on it is this frontend's
        try:
            b.proc = subprocess.Popen(argv, cwd=e.get("cwd") or sr.RUN_HOME, env=env, stdin=subprocess.DEVNULL,
                                      stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, **kw)
        finally:
            logf.close()
        b.proc_profile, b.proc_started = prof, time.time()
        b.last_exit = None
        log(f"{b.key}: frontend started, pid {b.proc.pid}, profile {prof}")

    def wait_http(self, b: Backend, timeout: float, need_loaded: bool = False) -> None:
        port = int(self.model(b)["backend_port"])
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.proc_alive(b):
                code = b.proc.poll() if b.proc else None
                raise Busy(f"{b.key}: the frontend exited (code {code}) -- see "
                           f"{sr.frontend_log_path(b.key)}: {_tail(sr.frontend_log_path(b.key))}", 60)
            st = self.probe(b, timeout=3)
            if st is not None and (st or not need_loaded):
                return
            time.sleep(1.0)
        raise Busy(f"{b.key}: no answer on :{port} within {timeout:.0f}s", 60)

    def stop_proc(self, b: Backend) -> None:
        if self.proc_alive(b):
            self.poll_metrics(b)                   # bank its token counts before they go with it
        p, b.proc = b.proc, None
        if p and p.poll() is None:
            log(f"{b.key}: stopping frontend pid {p.pid}")
            kill_tree(p.pid, 45)
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                pass

    # ---------------------------------------------------------------- probes
    def probe(self, b: Backend, timeout: float = 4.0) -> bool | None:
        """Loaded? True/False, or None if the frontend does not answer."""
        port = int(self.model(b)["backend_port"])
        try:
            if self.api(b) == "strata":
                st, doc = bhttp(port, "GET", "/v1/status", timeout=timeout)
                return bool(doc.get("loaded")) if st == 200 else None
            st, doc = bhttp(port, "GET", "/health", timeout=timeout)
            if st != 200:
                return None
            return doc.get("status") == "ok" and not doc.get("unloaded")
        except (OSError, http.client.HTTPException):
            return None

    def poll_metrics(self, b: Backend) -> None:
        if not self.proc_alive(b):
            return
        port = int(self.model(b)["backend_port"])
        try:
            st, doc = bhttp(port, "GET", "/metrics", timeout=5)
        except (OSError, http.client.HTTPException):
            return
        if st != 200:
            return
        b.last_metrics = time.time()
        live = doc.get("live") or {}
        b.live = {k: live.get(k) for k in ("state", "phase", "queued", "generated", "prompt_tokens",
                                           "prompt_read", "tok_s", "tok_s_mean", "prefill_tok_s_mean",
                                           "parallel", "running", "waiting")
                  if live.get(k) is not None}
        if isinstance(live.get("slots"), list):          # Strata batch slots: how many are reading or decoding
            b.live["slots_busy"] = sum(1 for x in live["slots"] if isinstance(x, dict) and x.get("state") != "idle")
        reqs = doc.get("requests") or []
        if reqs:
            last = reqs[-1]
            b.live["last_request"] = {k: last.get(k) for k in ("time", "prompt_tokens", "output_tokens",
                                                               "decode_tok_s", "prompt_ms", "duration_s")}
        if isinstance(doc.get("totals"), dict) and b.proc:
            self.tokens.sample(b.key, b.proc.pid, doc["totals"])
            b.engine_totals = dict(doc["totals"])
        hw = doc.get("hardware")
        b.gpus_hw = [g for g in (hw.get("gpus") or []) if isinstance(g, dict)] if isinstance(hw, dict) else []

    # ---------------------------------------------------------------- GPU arbitration
    def held(self) -> bool:
        if self.hold_until and time.time() >= self.hold_until:
            self.hold_until, self.hold_reason = 0.0, ""
        return bool(self.hold_until)

    def _others_waiting(self, b: Backend) -> bool:
        """Requests wait for another model, or for another profile of b than the one it runs."""
        return any(o is not b or (w.profile or o.profile) != b.proc_profile
                   for o in self.backends.values() for w in o.waiters)

    def _next_candidate(self) -> tuple[Backend, str] | None:
        """(model, profile) of the longest-waiting request the GPUs do not serve as they are."""
        best = None
        for o in self.backends.values():
            for w in o.waiters:
                want = w.profile or o.profile
                if o is self.owner and o.proc_profile == want:
                    continue
                if best is None or w.since < best[0]:
                    best = (w.since, o, want)
        return (best[1], best[2]) if best else None

    def acquire(self, b: Backend, timeout: float | None = None, profile: str | None = None) -> None:
        """Block until `b` owns the GPUs, loaded under `profile` (None: its own profile), then count one request
        in flight on it. Another profile of the loaded model is a swap like another model."""
        timeout = float(self.rs["queue_timeout_s"]) if timeout is None else timeout
        deadline = time.monotonic() + timeout
        with self.cv:
            w = _Waiter(profile)
            b.waiters.append(w)
            try:
                while True:
                    want = profile or b.profile
                    if not b.enabled:
                        raise Busy(f"{b.key} is stopped (strata_manager.py start {b.key})", 0)
                    if self.held():
                        left = int(self.hold_until - time.time())
                        raise Busy(f"the GPUs are on hold ({self.hold_reason or 'strata_manager.py hold'}); "
                                   f"{left}s left", min(max(left, 5), 600))
                    if time.time() < b.fail_until and b.fail_profile == want:
                        raise Busy(f"{b.key} ({want}) failed to load: {b.error}", int(b.fail_until - time.time()) + 1)
                    if self.owner is b and self.swapping is None and b.proc_profile == want:
                        if (b.pinned or not self._others_waiting(b)
                                or time.monotonic() - self.owner_since < float(self.rs["swap_grace_s"])):
                            b.inflight += 1
                            b.requests += 1
                            b.last_used = time.time()
                            return
                    elif self.swapping is None:
                        own = self.owner
                        if own is not None and own.pinned:
                            raise Busy(f"{own.key} ({own.proc_profile}) holds the GPUs and is pinned (keepalive); "
                                       f"`strata_manager.py keepalive {own.key} --off` releases it", 60)
                        if self._next_candidate() == (b, want) and (own is None or own.inflight == 0):
                            self.swapping = b.key
                            err = None
                            self.cv.release()
                            try:
                                self._switch(own, b, want)
                            except Exception as e:  # noqa: BLE001 -- every failure becomes a 503 for this model
                                err = e
                            finally:
                                self.cv.acquire()
                                self.swapping = None
                                self.cv.notify_all()
                            if err is not None:
                                b.error = str(err)
                                b.state = "error"
                                b.fail_until = time.time() + float(self.rs["fail_backoff_s"])
                                b.fail_profile = want
                                log(f"{b.key} ({want}): load failed: {err}")
                                if not isinstance(err, Busy):
                                    log(traceback.format_exc())
                                raise err if isinstance(err, Busy) else Busy(str(err), 30)
                            continue
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise Busy(f"timed out after {timeout:.0f}s waiting for the GPUs "
                                   f"(owner: {self.owner.key if self.owner else 'none'})", 30)
                    self.cv.wait(min(left, 2.0))
            finally:
                b.waiters.remove(w)

    def release(self, b: Backend) -> None:
        with self.cv:
            b.inflight = max(0, b.inflight - 1)
            b.last_used = time.time()
            b.last_metrics = 0.0                   # the monitor reads its counters on its next pass
            self.cv.notify_all()

    def _switch(self, old: Backend | None, new: Backend, want: str) -> None:
        """Make `new` the loaded model under profile `want` (called with swapping set, without the lock). `old`
        may be `new` itself under another profile: it unloads, and its frontend restarts with `want`."""
        t0 = time.monotonic()
        if old is not None and (old is not new or old.proc_profile != want):
            log(f"swap: {old.key} -> {new.key}" if old is not new
                else f"{new.key}: profile {old.proc_profile} -> {want}")
            self._unload(old)
            with self.cv:
                if self.owner is old:
                    self.owner = None
        self._clear_strays(exclude=new)
        self._wait_gpus(new)
        new.error = ""
        with new.plock:
            if not self.proc_alive(new) or new.proc_profile != want:
                if self.proc_alive(new):
                    self.stop_proc(new)
                new.state = "starting"
                self.spawn(new, want)
        if self.lazy(new):
            self.wait_http(new, 180)
        new.state = "loading"
        new.note = ""
        load_t = float(self.rs["load_timeout_s"])
        port = int(self.model(new)["backend_port"])
        if self.lazy(new):
            try:
                st, doc = bhttp(port, "POST", "/load", timeout=load_t)
            except (OSError, http.client.HTTPException) as e:
                raise Busy(f"{new.key}: /load failed: {e}; {_tail(sr.frontend_log_path(new.key))}", 60)
            if st != 200:
                msg = (doc.get("error") or {}).get("message") if isinstance(doc.get("error"), dict) else doc
                raise Busy(f"{new.key}: /load answered {st}: {msg}", 60)
        else:
            if self.probe(new) is False:           # up but unloaded: load it again
                try:
                    bhttp(port, "POST", "/models/load", {}, timeout=load_t)
                except (OSError, http.client.HTTPException):
                    pass
            self.wait_http(new, load_t, need_loaded=True)
        with self.cv:
            self.owner, self.owner_since = new, time.monotonic()
            new.state, new.loaded_since, new.last_used = "loaded", time.time(), time.time()
            new.fail_until = 0.0
        log(f"{new.key}: loaded ({want}) in {time.monotonic() - t0:.0f}s")

    def _unload(self, b: Backend, reason: str = "") -> None:
        """Give the GPUs back: the frontend's unload, else stop its process."""
        b.state = "unloading"
        t0 = time.monotonic()
        log(f"{b.key}: unloading{' (' + reason + ')' if reason else ''}")
        self.poll_metrics(b)
        ok = False
        port = int(self.model(b)["backend_port"])
        wait_s = float(self.rs["unload_wait_s"])
        if self.proc_alive(b):
            try:
                if self.api(b) == "strata":
                    st, doc = bhttp(port, "POST", f"/unload?wait={int(wait_s)}", timeout=wait_s + 60)
                    ok = st == 200 and doc.get("status") in ("unloaded", "not loaded")
                    if not ok:
                        log(f"{b.key}: /unload answered {st} {doc}")
                else:
                    deadline = time.monotonic() + wait_s
                    while time.monotonic() < deadline:
                        st, doc = bhttp(port, "POST", "/models/unload", {}, timeout=120)
                        if st == 200:
                            ok = True
                            break
                        if st != 409:
                            log(f"{b.key}: /models/unload answered {st} {doc}")
                            break
                        time.sleep(1.0)
            except (OSError, http.client.HTTPException) as e:
                log(f"{b.key}: unload request failed: {e}")
        if not ok and self.proc_alive(b):
            self.stop_proc(b)
        self._wait_release(b)
        b.loaded_since = 0.0
        b.state = "idle" if self.proc_alive(b) else ("down" if b.enabled else "off")
        log(f"{b.key}: unloaded in {time.monotonic() - t0:.0f}s" + ("" if ok else " (frontend stopped)"))
        if b.enabled and self.lazy(b) and not self.proc_alive(b):
            b.respawn_at = time.time() + 2

    def _our_pids(self) -> dict[int, Backend]:
        out = {}
        for o in self.backends.values():
            if self.proc_alive(o):
                for p in descendants(o.proc.pid):
                    out[p] = o
        return out

    def _wait_release(self, b: Backend, timeout: float = 90.0) -> None:
        """Until none of b's processes holds GPU memory."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ours = {p for p, o in self._our_pids().items() if o is b}
            if not any(h["pid"] in ours for h in gpu_holders()):
                return
            time.sleep(1.0)
        log(f"{b.key}: still holds GPU memory {timeout:.0f}s after the unload; stopping its frontend")
        self.stop_proc(b)

    def _clear_strays(self, exclude: Backend) -> None:
        """A non-owner of ours holding VRAM (a crash leftover, a vision encoder): unload it."""
        ours = self._our_pids()
        for h in gpu_holders():
            o = ours.get(h["pid"])
            if o is not None and o is not exclude and (h["mb"] or 0) > 300:
                log(f"{o.key}: holds {h['mb']} MiB on GPU{h['gpu']} without owning the GPUs; unloading it")
                self._unload(o, "stray")

    def _wait_gpus(self, b: Backend) -> None:
        need = list(self.model(b).get("gpus", [0]) or [])
        if not need:                               # a model that declares no GPUs (tests, a CPU engine)
            return
        free_mib = int(self.rs["gpu_free_mib"])
        deadline = time.monotonic() + float(self.rs["gpu_wait_s"])
        noted = False
        while True:
            gpus = query_gpus()
            busy = [i for i in need if gpus.get(i, {}).get("used_mb", 0) >= free_mib]
            if not busy:
                if noted:
                    log(f"{b.key}: GPUs free again")
                return
            holders = [h for h in gpu_holders() if h["gpu"] in busy]
            desc = "; ".join(f"GPU{h['gpu']} pid {h['pid']} {h['mb'] or '?'} MiB {h['cmd'][:60]}"
                             for h in holders) or ", ".join(f"GPU{i} {gpus[i]['used_mb']} MiB" for i in busy)
            b.state, b.note = "waiting-gpu", desc
            if not noted:
                log(f"{b.key}: waiting for the GPUs: {desc}")
                noted = True
            if time.monotonic() >= deadline:
                raise Busy(f"the GPUs stayed busy for {self.rs['gpu_wait_s']}s: {desc}", 120)
            if self.stop_evt.wait(5.0):
                raise Busy("the router is stopping", 30)

    # ---------------------------------------------------------------- control operations
    def op_load(self, b: Backend, profile: str | None = None) -> None:
        self.acquire(b, profile=profile)
        self.release(b)

    def op_unload(self, b: Backend | None, force: bool = False, reason: str = "") -> str:
        """Unload `b` (or whatever is loaded). Waits for its running requests."""
        deadline = time.monotonic() + float(self.rs["unload_wait_s"])
        with self.cv:
            while True:
                target = b or self.owner
                if target is None or (self.owner is not target and not self.proc_alive(target)):
                    return "not loaded"
                if self.swapping is None and (target.inflight == 0 or force):
                    break
                if time.monotonic() > deadline:
                    raise Busy(f"{target.key} is still busy", 30)
                self.cv.wait(1.0)
            self.swapping = "unload"
        try:
            if self.owner is target or self.probe(target):
                self._unload(target, reason or "requested")
        finally:
            with self.cv:
                if self.owner is target:
                    self.owner = None
                self.swapping = None
                self.cv.notify_all()
        return "unloaded"

    def op_enable(self, b: Backend, profile: str | None = None) -> None:
        m = self.model(b)
        if profile:
            if profile not in m["profiles"]:
                raise Busy(f"{b.key} has no profile {profile!r} ({', '.join(m['profiles'])})", 0, 400)
            if profile != b.profile:
                self.op_restart(b, profile)
        b.enabled = True
        b.fail_until = 0.0
        b.error = ""
        if b.state == "off":
            b.state = "down"
        self.open_listener(b)
        with b.plock:
            if self.lazy(b) and not self.proc_alive(b):
                self.spawn(b)
                b.state = "idle"
        self.save_state()

    def op_disable(self, b: Backend) -> None:
        b.enabled = False
        b.pinned = False
        with self.cv:
            self.cv.notify_all()
        self.op_unload(b, reason="stopped")
        with b.plock:
            self.stop_proc(b)
        self.close_listener(b)
        b.state = "off"
        self.save_state()

    def op_restart(self, b: Backend, profile: str | None = None) -> None:
        m = self.model(b)
        if profile and profile not in m["profiles"]:
            raise Busy(f"{b.key} has no profile {profile!r} ({', '.join(m['profiles'])})", 0, 400)
        was_owner = self.owner is b
        self.op_unload(b, reason="restart")
        with b.plock:
            self.stop_proc(b)
            if profile:
                b.profile = profile
            b.fail_until, b.error = 0.0, ""
            if b.enabled and self.lazy(b):
                self.spawn(b)
                b.state = "idle"
            elif b.enabled:
                b.state = "down"
        self.save_state()
        if was_owner and b.enabled:
            threading.Thread(target=self._bg_load, args=(b,), daemon=True).start()

    def _bg_load(self, b: Backend, profile: str | None = None) -> None:
        try:
            self.op_load(b, profile)
        except Busy as e:
            log(f"{b.key}: background load: {e}")

    def parallel_of(self, b: Backend, profile: str | None = None) -> int:
        """Requests at once b's engine is asked for under `profile` (default: its own; the engine may run fewer:
        live.parallel says what a Strata engine took)."""
        try:
            return sr.parallel_for(self.reg, b.key, profile or b.profile)
        except (sr.RegistryError, KeyError):
            return 1

    def context_of(self, b: Backend, profile: str | None = None) -> int | None:
        """The context window of b under `profile` (default: its own), its --max-context; cached per profile."""
        ck = (b.key, profile or b.profile)
        if ck not in self.ctx_cache:
            try:
                self.note_context(b, sr.build_run_config(b.key, self.model(b), ck[1]), ck[1])
            except (sr.RegistryError, OSError, ValueError):
                self.ctx_cache[ck] = None
        return self.ctx_cache.get(ck)

    def note_context(self, b: Backend, cfg: dict, profile: str) -> None:
        v = sr.get_arg(cfg.get("args") or [], "--max-context")
        self.ctx_cache[(b.key, profile)] = int(v) if isinstance(v, str) and v.isdigit() else None

    def label_of(self, b: Backend, profile: str) -> tuple[str, str]:
        """(the model it runs, its quant) for b under `profile`, cached until the registry reloads."""
        ck = (b.key, profile)
        if ck not in self.label_cache:
            self.label_cache[ck] = (sr.profile_weights(self.reg, b.key, profile),
                                    sr.profile_quant(self.reg, b.key, profile))
        return self.label_cache[ck]

    def model_entry(self, b: Backend, profile: str | None = None) -> dict:
        """b (or one of its named profiles) as an OpenAI /v1/models entry, with the context fields clients size
        their prompts by."""
        m = self.model(b)
        prof = profile or b.profile
        names = sr.profile_names(m, profile) if profile else sr.model_names(b.key, m)
        d = {"id": names[0], "object": "model", "created": int(self.started), "owned_by": "strata",
             "name": m.get("name", b.key) + (f" [{profile}]" if profile else ""), "aliases": names[1:],
             "status": {"value": "loaded" if self.owner is b and self.run_profile(b) == prof else "unloaded"},
             "port": self.ports(b).get(profile, m["port"]), "profile": prof}
        d["weights"], d["quant"] = self.label_of(b, prof)
        ctx = self.context_of(b, prof)
        if ctx:
            d.update({"max_model_len": ctx, "context_length": ctx, "max_context_length": ctx,
                      "meta": {"n_ctx": ctx}})
        return d

    def op_reload_registry(self) -> list[str]:
        reg = sr.load_registry()
        notes = []
        # Models gone from the registry are disabled (unloaded, listener closed) while the OLD registry is still
        # live: op_disable looks the model up, and doing it after the swap raised KeyError half-way through,
        # leaving a backend with no registry entry that broke every status call.
        with self.cv:
            gone = [k for k in self.backends if k not in reg["models"]]
        for k in gone:
            self.op_disable(self.backends[k])
        with self.cv:
            for k in gone:
                self.backends.pop(k, None)
                notes.append(f"removed {k}")
            self.reg, self.rs = reg, sr.router_settings(reg)
            self.ctx_cache.clear()
            self.label_cache.clear()
            for k in reg["models"]:
                if k not in self.backends:
                    nb = Backend(k)
                    nb.profile = reg["models"][k]["default_profile"]
                    self.backends[k] = nb
                    notes.append(f"added {k} (stopped; `start {k}` serves it)")
        for b in self.backends.values():
            if b.profile not in reg["models"][b.key]["profiles"]:
                notes.append(f"{b.key}: profile {b.profile} is gone; now {reg['models'][b.key]['default_profile']}")
                b.profile = reg["models"][b.key]["default_profile"]
            want = self.ports(b)
            for prof, srv in list(b.listeners.items()):
                if want.get(prof) != srv.server_address[1]:
                    self.close_listener(b, prof)
                    notes.append(f"{b.key}: closed :{srv.server_address[1]}"
                                 + (f" ({b.key}/{prof} now :{want[prof]})" if prof in want else ""))
            if b.enabled:
                self.open_listener(b)
        self.save_state()
        return notes

    # ---------------------------------------------------------------- monitor
    def monitor(self) -> None:
        last_save = 0.0
        while not self.stop_evt.wait(3.0):
            try:
                self._monitor_once()
                if time.time() - last_save > 30:
                    self.tokens.save()
                    self.keys.save()
                    last_save = time.time()
            except Exception:  # noqa: BLE001 -- the monitor must survive anything
                log("monitor: " + traceback.format_exc())

    def _monitor_once(self) -> None:
        now = time.time()
        for b in list(self.backends.values()):
            if b.enabled and len(b.listeners) < len(self.ports(b)):
                self.open_listener(b)
            if b.proc is not None and b.proc.poll() is not None:
                code = b.proc.returncode
                b.proc, b.last_exit = None, code
                log(f"{b.key}: frontend exited with code {code}")
                with self.cv:
                    if self.owner is b:
                        self.owner = None
                    b.state = "down" if b.enabled else "off"
                    self.cv.notify_all()
                if b.enabled and self.lazy(b):
                    b.respawn_at = now + b.respawn_delay
                    b.respawn_delay = min(b.respawn_delay * 2, 300)
            if (b.enabled and self.lazy(b) and b.proc is None and self.swapping != b.key
                    and now >= b.respawn_at and b.state != "unloading" and b.plock.acquire(blocking=False)):
                try:
                    if b.proc is None and b.enabled:
                        self.spawn(b)
                        b.state = "idle"
                except Exception as e:  # noqa: BLE001
                    b.error = str(e)
                    b.respawn_at = now + b.respawn_delay
                    b.respawn_delay = min(b.respawn_delay * 2, 300)
                    log(f"{b.key}: respawn failed: {e}")
                finally:
                    b.plock.release()
            if self.proc_alive(b) and now - b.proc_started > 600:
                b.respawn_delay = 5.0
            due = 5 if b is self.owner else 60
            if self.proc_alive(b) and now - b.last_metrics > due:
                self.poll_metrics(b)

        own = self.owner
        if own is None or self.swapping is not None or own.inflight or own.waiters:
            return
        loaded = self.probe(own)
        if loaded is False:
            with self.cv:
                if self.owner is own and own.inflight == 0 and self.swapping is None:
                    log(f"{own.key}: no longer loaded (engine ended); the GPUs are free")
                    self.owner = None
                    own.state = "idle" if self.proc_alive(own) else "down"
                    own.loaded_since = 0.0
                    self.cv.notify_all()
            return
        idle = self.idle_unload_s(own)
        if not own.pinned and idle > 0 and now - own.last_used >= idle and not self._others_waiting(own):
            try:
                self.op_unload(own, reason=f"idle {idle:.0f}s")
            except Busy:
                pass
        if self.held() and not own.pinned:
            try:
                self.op_unload(own, reason="hold")
            except Busy:
                pass

    # ---------------------------------------------------------------- status
    def status(self) -> dict:
        now = time.time()
        models = {}
        for k, b in self.backends.items():
            m = self.model(b)
            idle = self.idle_unload_s(b)
            st = b.state
            if self.owner is b and self.swapping is None:
                st = "loaded"
            models[k] = {
                "name": m.get("name", k), "model_id": m.get("model_id", k), "names": sr.model_names(k, m),
                "engine": m["engine"], "port": m["port"], "backend_port": m["backend_port"],
                "enabled": b.enabled, "profile": b.profile, "default_profile": m["default_profile"],
                "profile_desc": sr.effective_profile(m, b.profile)["desc"],
                "running_profile": b.proc_profile if self.proc_alive(b) else None,
                "profile_ports": {p: port for p, port in self.ports(b).items() if p},
                "parallel": self.parallel_of(b),
                "parallel_running": b.spawned_parallel if self.proc_alive(b) else None,
                "profiles": list(m["profiles"]), "pinned": b.pinned, "state": st, "note": b.note,
                "error": b.error if (b.error and now < b.fail_until + 600) else "",
                "inflight": b.inflight, "waiting": len(b.waiters), "requests": b.requests,
                "pid": b.proc.pid if self.proc_alive(b) else None,
                "frontend_up_s": int(now - b.proc_started) if self.proc_alive(b) else None,
                "last_exit": b.last_exit, "last_used": int(b.last_used),
                "loaded_since": int(b.loaded_since) if b.loaded_since else None,
                "idle_unload_s": idle,
                "idle_left_s": (max(0, int(idle - (now - b.last_used)))
                                if self.owner is b and idle > 0 and not b.pinned and not b.inflight else None),
                "listening": None in b.listeners, "listen_error": b.listen_error,
                "live": b.live, "gpus": m.get("gpus"),
            }
        return {
            "router": {"version": VERSION, "pid": os.getpid(), "started": int(self.started),
                       "host": self.rs["host"], "port": self.rs["port"],
                       "owner": self.owner.key if self.owner else None,
                       "owner_since_s": int(time.monotonic() - self.owner_since) if self.owner else None,
                       "swapping": self.swapping,
                       "api_key": self.keys.enabled,
                       "hold": ({"until": int(self.hold_until), "reason": self.hold_reason}
                                if self.held() else None),
                       "settings": self.rs},
            "models": models,
            "tokens": self.tokens.summary(),
            "api_keys": self.keys.summary() if self.keys.enabled else [],
        }

    # ---------------------------------------------------------------- metrics
    def end_request(self, rec: dict) -> None:
        """A model request is over: count its tokens against its client and keep it for /router/metrics."""
        sniff = rec.pop("_sniff", None)
        usage = sniff.finish() if sniff else {}
        rec.update(usage)
        rec["duration_s"] = round(time.monotonic() - rec.pop("_t0"), 3)
        rec["status"] = rec.get("status") or 500          # no answer at all: it failed in the router
        rec["t_ns"] = time.time_ns()
        self.keys.end(rec["client_id"], rec["client"], rec["model"], rec.pop("ip", ""), rec["status"], usage)
        self.events.append(rec)

    def metrics_lines(self, window_s: float = 60.0) -> str:
        """Everything worth graphing, as InfluxDB line protocol: gauges without a timestamp (the scraper's
        time), and each model request finished in the last `window_s` seconds stamped with its end. A
        request is sent again on every scrape inside the window; Influx keeps one point per series and
        timestamp, so the window only has to cover the scrape interval (plus a missed scrape or two)."""
        now = time.time()
        st = self.status()
        r = st["router"]
        lines: list[str] = []

        def add(measurement: str, tags: dict, fields: dict, ts: int | None = None) -> None:
            line = lp_line(measurement, tags, fields, ts)
            if line:
                lines.append(line)

        ms = st["models"]
        add("strata_router", {}, {
            "version": r["version"], "owner": r["owner"] or "", "loaded": int(r["owner"] is not None),
            "swapping": r["swapping"] or "", "held": int(r["hold"] is not None),
            "uptime_s": int(now - r["started"]), "models_enabled": sum(1 for m in ms.values() if m["enabled"]),
            "inflight": sum(m["inflight"] for m in ms.values()), "waiting": sum(m["waiting"] for m in ms.values())})
        toks = st["tokens"]["models"]
        for k, m in ms.items():
            b = self.backends.get(k)
            if b is None:
                continue
            prof = m["running_profile"] or m["profile"] or m["default_profile"]
            weights, quant = self.label_of(b, prof)
            live = m["live"] if self.proc_alive(b) and now - b.last_metrics < 30 else {}
            busy = bool(_i(live.get("running")) or live.get("state") in ("generating", "prefill", "reading"))
            t = toks.get(k) or {}
            add("strata_model", {"model": k, "engine": m["engine"], "profile": prof}, {
                "state": m["state"], "loaded": int(m["state"] == "loaded"), "enabled": int(m["enabled"]),
                "pinned": int(m["pinned"]), "weights": weights or "", "quant": quant or "",
                "inflight": m["inflight"], "waiting": m["waiting"], "requests": m["requests"],
                "parallel": _i(m["parallel_running"] or m["parallel"]), "idle_left_s": _i(m["idle_left_s"]),
                "loaded_for_s": int(now - m["loaded_since"]) if m["loaded_since"] else None,
                "tokens_in": _i(t.get("in")), "tokens_out": _i(t.get("out")),
                **({"phase": str(live.get("phase") or live.get("state") or ""),
                    "engine_running": _i(live.get("running")), "engine_waiting": _i(live.get("waiting")),
                    "engine_queued": _i(live.get("queued")), "slots_busy": _i(live.get("slots_busy")),
                    "tok_s": _f(live.get("tok_s")) if busy else 0.0,
                    "tok_s_mean": _f(live.get("tok_s_mean")), "prefill_tok_s_mean": _f(live.get("prefill_tok_s_mean")),
                    "generated": _i(live.get("generated")) if busy else 0,
                    "prompt_tokens": _i(live.get("prompt_tokens")) if busy else 0} if live else {})})
            et = b.engine_totals if self.proc_alive(b) else {}
            if et:      # counters since the frontend started (they restart at 0 with it)
                add("strata_engine", {"model": k, "engine": m["engine"]}, {
                    **{f: _i(et.get(f)) for f in ("requests", "prompt_tokens", "reused", "output_tokens",
                                                  "drafts_offered", "drafts_accepted")},
                    "prompt_ms": _f(et.get("prompt_ms")), "decode_ms": _f(et.get("decode_ms"))})
            if m["state"] == "loaded" and b.experts:
                add("strata_experts", {"model": k}, b.experts.fields())
            if b is self.owner and live:
                for g in b.gpus_hw:
                    add("strata_gpu", {"gpu": _i(g.get("index")), "model": k}, {
                        "pcie_rx_mb_s": _f(g.get("pcie_rx_mb")), "pcie_tx_mb_s": _f(g.get("pcie_tx_mb"))})
        for c in self.keys.clients():
            add("strata_client", {"client": c["name"]}, {
                "active": int(c["active"]), "inflight": c["inflight"], "requests": _i(c["requests"]) or 0,
                "answers": _i(c["answers"]) or 0, "errors": _i(c["errors"]) or 0,
                "tokens_in": _i(c["in"]) or 0, "tokens_out": _i(c["out"]) or 0,
                "tokens_cached": _i(c["cached"]) or 0, "last_used": _i(c["last_used"])})
            for model, v in c["models"].items():
                add("strata_client_model", {"client": c["name"], "model": model}, {
                    "answers": _i(v.get("answers")) or 0, "errors": _i(v.get("errors")) or 0,
                    "tokens_in": _i(v.get("in")) or 0, "tokens_out": _i(v.get("out")) or 0,
                    "tokens_cached": _i(v.get("cached")) or 0})
        since = time.time_ns() - int(window_s * 1e9)
        for e in self.events.copy():
            if e["t_ns"] < since:
                continue
            add("strata_request", {"model": e["model"], "profile": e.get("profile"), "client": e["client"],
                                   "endpoint": e["endpoint"], "status": e["status"],
                                   "stream": {True: "stream", False: "json"}.get(e.get("stream"))}, {
                "status_code": e["status"], "tokens_in": e.get("in", 0), "tokens_out": e.get("out", 0),
                "tokens_cached": e.get("cached", 0), "duration_s": float(e["duration_s"]),
                "wait_s": _f(e.get("wait_s")), "decode_tok_s": _f(e.get("decode_tok_s")),
                "prefill_tok_s": _f(e.get("prefill_tok_s")), "prompt_ms": _f(e.get("prompt_ms")),
                "decode_ms": _f(e.get("decode_ms"))}, e["t_ns"])
        return "\n".join(lines) + "\n"

    # ---------------------------------------------------------------- shutdown
    def shutdown(self) -> None:
        """Stop every frontend (and so its engine); called once, from the main thread."""
        self.stop_evt.set()
        log("router stopping")
        self.save_state()
        self.tokens.save()
        self.keys.save()
        for b in self.backends.values():
            if self.proc_alive(b):
                self.poll_metrics(b)
        self.tokens.save()
        threads = [threading.Thread(target=self.stop_proc, args=(b,)) for b in self.backends.values()
                   if self.proc_alive(b)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)


def _rotate(path: str, keep: int = 3, max_bytes: int = 64 << 20) -> None:
    try:
        if os.path.getsize(path) < max_bytes:
            return
    except OSError:
        return
    for i in range(keep - 1, 0, -1):
        older, newer = f"{path}.{i}", (f"{path}.{i - 1}" if i > 1 else path)
        if os.path.exists(newer):
            try:
                os.replace(newer, older)
            except OSError:
                pass


def _tail(path: str, n: int = 6) -> str:
    try:
        with open(path, errors="replace") as f:
            lines = [ln.rstrip() for ln in f.readlines()[-n:]]
        return " | ".join(ln for ln in lines if ln)[-600:]
    except OSError:
        return ""


# =============================================================================
# HTTP
# =============================================================================
class ProxyServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128

    def __init__(self, addr, router: Router, backend: Backend | None, profile: str | None = None):
        self.router = router
        self.backend = backend            # None: the router port (the request's "model" picks)
        self.profile = profile            # a profile's own port: requests here run that profile
        super().__init__(addr, Handler)

    def handle_error(self, request, client_address) -> None:
        # A client that drops a keep-alive socket (RST) or goes away mid-reply is routine; the
        # default prints a full traceback for each one into the journal.
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


STATUS_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Strata router</title>
<meta http-equiv="refresh" content="5"><style>
body{font:14px system-ui,sans-serif;margin:2em;background:#111;color:#ddd}table{border-collapse:collapse}
td,th{padding:4px 12px;border-bottom:1px solid #333;text-align:left}.loaded{color:#6c6}.off{color:#777}
.err{color:#e66}a{color:#8bf}code{color:#fc6}</style></head><body><h2>Strata router</h2>%s</body></html>"""


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ProxyServer
    server_version = "strata-router/" + VERSION
    authed = False                       # this request carried a valid client key
    client_id, client_name = ANON_ID, ANON_NAME     # whose it is (the key's id and name)

    def log_message(self, fmt, *args):   # the frontends log requests; the router logs decisions
        pass

    # ------------------------------------------------------------ plumbing
    def _client_ip(self) -> str:
        return self.client_address[0] if self.client_address else ""

    def _loopback(self) -> bool:
        ip = self._client_ip()
        return ip.startswith("127.") or ip in ("::1", "::ffff:127.0.0.1")

    def _has_body(self) -> bool:
        return ("chunked" in (self.headers.get("Transfer-Encoding") or "").lower()
                or (self.headers.get("Content-Length") or "0").strip() not in ("", "0"))

    def _read_body(self, limit: int) -> bytes | None:
        """The request body, at most `limit` bytes (BodyTooLarge past that, before reading it)."""
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            out = bytearray()
            while True:
                line = self.rfile.readline(65537)
                size = int(line.split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline(65537) not in (b"\r\n", b"\n", b""):
                        pass
                    return bytes(out)
                if len(out) + size > limit:
                    raise BodyTooLarge(len(out) + size)
                out += self.rfile.read(size)
                self.rfile.readline(3)
        n = int(self.headers.get("Content-Length") or 0)
        if n > limit:
            raise BodyTooLarge(n)
        return self.rfile.read(n) if n > 0 else (b"" if self.command in ("POST", "PUT", "PATCH") else None)

    def _send_json(self, status: int, doc, headers: dict | None = None) -> None:
        data = json.dumps(doc, indent=1).encode() + b"\n"
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _client_key(self) -> tuple[str, dict] | None:
        """(key id, entry) of the client's key when it sent a valid one (Bearer or x-api-key)."""
        auth = self.headers.get("Authorization") or ""
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else (self.headers.get("x-api-key") or "").strip()
        return self.server.router.keys.match(given, self._client_ip())

    def _needs_key(self, path: str) -> bool:
        if self.command == "OPTIONS" or path in PUBLIC_PATHS and self.command in ("GET", "HEAD"):
            return False
        if path.startswith("/router/") and (path not in ROUTER_READ or self._loopback()):
            return False                  # the control API checks its own token; status for the manager
        if self.command in ("GET", "HEAD") and not path.startswith(API_PREFIXES):
            return False                  # web chat pages and files
        return True

    def _send_busy(self, e: Busy) -> None:
        # One body both client families read: OpenAI's error.message and Anthropic's type/error.type.
        err_type = "invalid_request_error" if e.status == 400 else "overloaded_error"
        self._send_json(e.status, {"type": "error", "error": {"type": err_type, "code": "model_unavailable",
                                                              "message": str(e)}},
                        {"Retry-After": e.retry_after} if e.retry_after else None)

    def _send_html(self, status: int, html: str) -> None:
        data = html.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()

    def do_PUT(self):
        self._handle()

    def do_DELETE(self):
        self._handle()

    def do_PATCH(self):
        self._handle()

    def do_HEAD(self):
        self._handle()

    def do_OPTIONS(self):
        self._handle()

    # ------------------------------------------------------------ dispatch
    def _handle(self):
        router = self.server.router
        path = urlsplit(self.path).path.rstrip("/") or "/"
        b, prof = self.server.backend, self.server.profile
        # The key is checked on the headers alone: a client without one never gets its body read.
        hit = self._client_key() if router.keys.enabled else None
        self.authed = hit is not None
        self.client_id, self.client_name = (hit[0], hit[1]["name"]) if hit else (ANON_ID, ANON_NAME)
        if router.keys.enabled and not self.authed and self._needs_key(path):
            pending = self._has_body()
            self.close_connection = self.close_connection or pending
            return self._send_json(401, {"type": "error", "error": {
                "type": "authentication_error", "code": "invalid_api_key",
                "message": "missing or wrong API key: send 'Authorization: Bearer <key>' or 'x-api-key: <key>'"}},
                {"WWW-Authenticate": 'Bearer realm="strata"', **({"Connection": "close"} if pending else {})})
        limit = int(float(router.rs.get("max_body_mib") or sr.ROUTER_DEFAULTS["max_body_mib"]) * (1 << 20))
        try:
            body = self._read_body(limit)
        except BodyTooLarge as e:
            self.close_connection = True
            return self._send_json(413, {"type": "error", "error": {
                "type": "invalid_request_error", "code": "request_too_large",
                "message": f"request body of {e.args[0]} bytes is over the router's limit of {limit} "
                           f"(router.max_body_mib)"}}, {"Connection": "close"})
        except (ValueError, OSError):
            self.close_connection = True
            return
        try:
            if b is None:
                if path.startswith("/router"):
                    return self._control(path, body)
                if path == "/" and self.command in ("GET", "HEAD"):
                    return self._status_page()
                if path in ("/health", "/v1/health") and self.command in ("GET", "HEAD"):
                    return self._send_json(200, {"status": "ok", "service": "strata-router",
                                                 "owner": router.owner.key if router.owner else None})
                if path in ("/v1/models", "/models", "/api/tags") and self.command in ("GET", "HEAD"):
                    return self._models_list(path)
                if path.startswith(("/v1/models/", "/models/")) and self.command in ("GET", "HEAD"):
                    name = unquote(path.split("/models/", 1)[1])
                    hit = sr.find_target(router.reg, name)
                    if hit is None or not router.backends[hit[0]].enabled:
                        return self._send_json(404, {"type": "error", "error": {
                            "type": "not_found_error", "code": "model_not_found", "message": f"no model {name!r}"}})
                    return self._send_json(200, router.model_entry(router.backends[hit[0]], hit[1]))
                picked = self._pick_backend(body)
                if picked is None:
                    return
                b, prof = picked
            elif prof is None:
                prof = self._profile_named(b, body)
            return self._proxy(b, path, body, prof)
        except Busy as e:
            self._send_busy(e)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:  # noqa: BLE001 -- answer, log, keep serving
            log(f"{self.command} {self.path}: {traceback.format_exc()}")
            try:
                self._send_json(500, {"type": "error", "error": {"type": "api_error", "message": str(e)}})
            except OSError:
                self.close_connection = True

    def _foreign_origin(self) -> bool:
        origin = (self.headers.get("Origin") or "").rstrip("/")
        return bool(origin) and origin.split("://", 1)[-1] != self.headers.get("Host", "")

    def _model_name(self, body: bytes | None) -> str:
        """The request's "model": from a JSON body, else ?model=."""
        if body:
            try:
                doc = json.loads(body)
                if isinstance(doc, dict) and doc.get("model"):
                    return str(doc["model"])
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
        return (parse_qs(urlsplit(self.path).query).get("model") or [""])[0]

    def _profile_named(self, b: Backend, body: bytes | None) -> str | None:
        """On a model's own port: the profile the request names by one of its profile names (else None)."""
        m = self.server.router.model(b)
        if not any(p.get("names") for p in m["profiles"].values()):
            return None
        hit = sr.find_target(self.server.router.reg, self._model_name(body))
        return hit[1] if hit and hit[0] == b.key else None

    def _pick_backend(self, body: bytes | None) -> tuple[Backend, str | None] | None:
        """The router port's (model, profile) for the request; None after answering an error."""
        router = self.server.router
        name = self._model_name(body)
        if name:
            hit = sr.find_target(router.reg, name)
            if hit is None:
                avail = [n for k, m in router.reg["models"].items() if router.backends[k].enabled
                         for n in [sr.model_names(k, m)[0]] + [sr.profile_names(m, p)[0] for p in m["profiles"]
                                                               if sr.profile_names(m, p)]]
                self._send_json(404, {"type": "error", "error": {
                    "type": "not_found_error", "code": "model_not_found",
                    "message": f"no model {name!r} here; this router serves: {', '.join(avail)}"}})
                return None
            return router.backends[hit[0]], hit[1]
        own = router.owner
        if own is not None:
            return own, router.run_profile(own)              # no name: the loaded model, as it runs
        dm = router.rs.get("default_model") or ""
        hit = sr.find_target(router.reg, dm) if dm else None
        if hit is None:
            self._send_json(400, {"type": "error", "error": {
                "type": "invalid_request_error", "message": "name a model (\"model\": ...); GET /v1/models lists them"}})
            return None
        return router.backends[hit[0]], hit[1]

    def _models_list(self, path: str) -> None:
        router = self.server.router
        data, tags = [], []
        for k, b in router.backends.items():
            if not b.enabled:
                continue
            m = router.model(b)
            for prof in [None] + [p for p in m["profiles"] if sr.profile_names(m, p)]:
                e = router.model_entry(b, prof)
                data.append(e)
                tags.append({"name": e["id"], "model": e["id"], "modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                             "size": 0, "details": {"family": m.get("name", k), "quantization_level": e["quant"]}})
        if path == "/api/tags":
            return self._send_json(200, {"models": tags})
        self._send_json(200, {"object": "list", "data": data})

    def _status_page(self) -> None:
        router = self.server.router
        if router.keys.enabled and not self.authed and not self._loopback():
            # Other machines without a key learn only that this is the router, not what runs on it.
            return self._send_html(200, STATUS_PAGE % (
                "<p>An API key is required: send <code>Authorization: Bearer &lt;key&gt;</code> or "
                "<code>x-api-key</code> to <code>/v1/...</code>. Each model's own port serves a web chat "
                "that asks for the key once.</p>"))
        st = router.status()
        rows = []
        for k, m in st["models"].items():
            cls = "loaded" if m["state"] == "loaded" else ("off" if m["state"] == "off" else
                                                          ("err" if m["error"] else ""))
            err = f"<br>{html.escape(m['error'][:300])}" if m["error"] else ""
            note = f"<br>{html.escape(m['note'][:200])}" if m["note"] and m["state"] == "waiting-gpu" else ""
            rows.append(f"<tr class='{cls}'><td><b>{html.escape(m['name'])}</b><br>"
                        f"<code>{html.escape(m['model_id'])}</code></td>"
                        f"<td>:{m['port']}</td><td>{m['state']}{' (pinned)' if m['pinned'] else ''}{err}{note}</td>"
                        f"<td>{html.escape(m['profile'])}</td>"
                        f"<td>{m['inflight']} / {m['waiting']} (at once {m['parallel']})</td></tr>")
        r = st["router"]
        hold = f"<p class='err'>GPUs on hold: {r['hold']['reason']}</p>" if r["hold"] else ""
        body = (f"<p>Owner: <b>{r['owner'] or 'none'}</b> · port {r['port']} picks the model by "
                f"<code>\"model\"</code> · each model also has its own port.</p>{hold}"
                "<table><tr><th>model</th><th>port</th><th>state</th><th>profile</th><th>running / waiting</th></tr>"
                + "".join(rows) + "</table><p><a href='/router/status'>JSON</a> · "
                "<a href='/v1/models'>/v1/models</a></p>")
        self._send_html(200, STATUS_PAGE % body)

    # ------------------------------------------------------------ control API
    def _control(self, path: str, body: bytes | None) -> None:
        router = self.server.router
        if path == "/router/status" and self.command in ("GET", "HEAD"):
            return self._send_json(200, router.status())
        if path == "/router/metrics" and self.command in ("GET", "HEAD"):
            q = parse_qs(urlsplit(self.path).query)
            try:
                window = min(3600.0, max(0.0, float((q.get("window") or ["60"])[0])))
            except ValueError:
                return self._send_json(400, {"error": {"message": "window: seconds, e.g. ?window=60"}})
            data = router.metrics_lines(window).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(data)
            return
        if not self._loopback() or not secrets.compare_digest(self.headers.get("X-Strata-Control", ""),
                                                              router.token):
            return self._send_json(403, {"error": {"message": "control requests: loopback + control token only"}})
        if self.command != "POST":
            return self._send_json(405, {"error": {"message": "POST"}})
        try:
            req = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return self._send_json(400, {"error": {"message": "send JSON"}})
        op = path.removeprefix("/router/")
        b = None
        if req.get("model"):
            key = sr.find_model(router.reg, str(req["model"]))
            if key is None:
                return self._send_json(404, {"error": {"message": f"no model {req['model']!r}"}})
            b = router.backends[key]
        need_model = {"enable", "disable", "load", "restart", "pin", "profile"}
        if op in need_model and b is None:
            return self._send_json(400, {"error": {"message": f"{op}: name a model"}})
        log(f"control: {op} {json.dumps(req)}")
        if op == "enable":
            router.op_enable(b, req.get("profile"))
            if req.get("load"):
                router.op_load(b)
            return self._send_json(200, {"ok": True, "model": b.key, "profile": b.profile})
        if op == "disable":
            router.op_disable(b)
            return self._send_json(200, {"ok": True})
        if op == "load":
            prof = req.get("profile") or None
            if prof and prof not in router.model(b)["profiles"]:
                return self._send_json(400, {"error": {"message": f"{b.key} has no profile {prof!r}"}})
            if not b.enabled:
                router.op_enable(b)
            if req.get("wait", True):
                router.op_load(b, prof)
            else:
                threading.Thread(target=router._bg_load, args=(b, prof), daemon=True).start()
            return self._send_json(200, {"ok": True, "owner": router.owner.key if router.owner else None})
        if op == "unload":
            r = router.op_unload(b, force=bool(req.get("force")))
            return self._send_json(200, {"ok": True, "result": r})
        if op in ("restart", "profile"):
            prof = req.get("profile")
            router.op_restart(b, prof)
            return self._send_json(200, {"ok": True, "profile": b.profile})
        if op == "pin":
            b.pinned = bool(req.get("on", True))
            router.save_state()
            with router.cv:
                router.cv.notify_all()
            if b.pinned and req.get("load", True):
                threading.Thread(target=router._bg_load, args=(b,), daemon=True).start()
            return self._send_json(200, {"ok": True, "pinned": b.pinned})
        if op == "hold":
            if req.get("on", True):
                secs = float(req.get("seconds") or 3600)
                router.hold_until = time.time() + secs
                router.hold_reason = str(req.get("reason") or "held by strata_manager.py")
                router.save_state()
                if req.get("unload", True) and router.owner and not router.owner.pinned:
                    router.op_unload(router.owner, reason="hold")
                return self._send_json(200, {"ok": True, "until": int(router.hold_until)})
            router.hold_until, router.hold_reason = 0.0, ""
            router.save_state()
            with router.cv:
                router.cv.notify_all()
            return self._send_json(200, {"ok": True})
        if op == "reload":
            notes = router.op_reload_registry()
            return self._send_json(200, {"ok": True, "notes": notes})
        if op == "poll":
            for x in router.backends.values():
                router.poll_metrics(x)
            router.tokens.save()
            return self._send_json(200, {"ok": True})
        return self._send_json(404, {"error": {"message": f"unknown control op {op!r}"}})

    # ------------------------------------------------------------ the proxy
    def _proxy(self, b: Backend, path: str, body: bytes | None, prof: str | None = None) -> None:
        router = self.server.router
        if not b.enabled:
            raise Busy(f"{b.key} is stopped", 0)
        if self.command == "POST" and path in LOOPBACK_ONLY_POST and not router.keys.enabled and not self._loopback():
            return self._send_json(403, {"error": {"message": f"{path} only from this machine"}})
        if self.command == "POST" and (path in UNLOAD_POST or path in LOAD_POST) and self._foreign_origin():
            return self._send_json(403, {"error": {"message": "load/unload only from this server's own page"}})
        if self.command == "POST" and path in UNLOAD_POST:
            r = router.op_unload(b)
            return self._send_json(200, {"status": r, "model": b.key})
        if self.command == "POST" and path in LOAD_POST:
            router.op_load(b, prof)
            return self._send_json(200, {"status": "loaded", "model": b.key, "profile": router.run_profile(b)})
        if self.server.profile and path in ("/v1/models", "/models") and self.command in ("GET", "HEAD"):
            return self._send_json(200, {"object": "list", "data": [router.model_entry(b, prof)]})
        loads = self.command in ("POST", "PUT", "PATCH") and path not in NONLOAD_POST
        if not loads and not router.proc_alive(b) and b.enabled and router.lazy(b):
            # Its frontend may be starting (the router's own startup, a restart): wait for that to finish.
            if b.plock.acquire(timeout=30):
                b.plock.release()
        if not loads and not router.proc_alive(b):
            # Maya starts by loading, so its frontend is only up once it has been used.
            if path in ("/health", "/v1/health"):
                return self._send_json(200, {"status": "ok", "unloaded": True, "model": b.key,
                                             "note": "not loaded; any request loads it"})
            if path in ("/v1/models", "/models"):
                return self._send_json(200, {"object": "list", "data": [router.model_entry(b)]})
            owner = router.owner.key if router.owner else "nobody"
            return self._send_html(503, STATUS_PAGE % (
                f"<p><b>{router.model(b).get('name', b.key)}</b> is not loaded (the GPUs: {owner}). "
                f"Any chat request loads it, or <code>strata_manager.py load {b.key}</code>. "
                "This page reloads every 5 s.</p>"))
        rec = None
        ep = gen_endpoint(path) if loads and self.command == "POST" else None
        if ep:
            rec = {"_t0": time.monotonic(), "model": b.key, "endpoint": ep, "client_id": self.client_id,
                   "client": self.client_name, "ip": self._client_ip(), "status": 0, "stream": None}
            router.keys.begin(self.client_id)
        try:
            if loads:
                router.acquire(b, profile=prof)
            if rec is not None:
                rec["wait_s"] = round(time.monotonic() - rec["_t0"], 3)    # its turn on the GPUs (a swap)
                rec["profile"] = router.run_profile(b)
            try:
                self._forward(b, body, rec)
            finally:
                if loads:
                    router.release(b)
        except Busy as e:
            if rec is not None:
                rec["status"] = e.status
            raise
        finally:
            if rec is not None:
                try:
                    router.end_request(rec)
                except Exception:  # noqa: BLE001 -- accounting must never fail an answered request
                    log("metrics: " + traceback.format_exc())

    def _forward(self, b: Backend, body: bytes | None, rec: dict | None = None) -> None:
        router = self.server.router
        port = int(router.model(b)["backend_port"])
        conn = http.client.HTTPConnection(router.rs["backend_host"], port, timeout=3600)
        try:
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() not in HOP_BY_HOP and k.lower() != "content-length"}
            if router.keys.enabled:
                # The frontends know only the backend key: a client's valid key is swapped for it, anything
                # else is dropped (the frontend then answers its own public pages, 401 for the rest).
                headers = {k: v for k, v in headers.items() if k.lower() not in CLIENT_AUTH_HEADERS}
                if self.authed and router.backend_key:
                    headers["Authorization"] = f"Bearer {router.backend_key}"
            headers["X-Forwarded-For"] = self._client_ip()
            headers["X-Forwarded-Proto"] = "http"
            if body is not None:
                headers["Content-Length"] = str(len(body))
            try:
                deadline = time.monotonic() + 30
                while True:
                    try:
                        conn.request(self.command, self.path, body=body, headers=headers)
                        break
                    except ConnectionRefusedError:
                        # A frontend that has just been started is not listening yet.
                        if time.monotonic() > deadline or not router.proc_alive(b):
                            raise
                        conn.close()
                        time.sleep(0.25)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as e:
                if rec is not None:
                    rec["status"] = 502
                return self._send_json(502, {"type": "error", "error": {
                    "type": "api_error", "message": f"{b.key}: the model server did not answer: {e}"}})
            self.send_response_only(resp.status, resp.reason)
            sniff = None
            if rec is not None:
                ctype = resp.getheader("Content-Type") or ""
                rec["status"], rec["stream"] = resp.status, ctype.lower().startswith("text/event-stream")
                sniff = rec["_sniff"] = UsageSniffer(ctype, resp.getheader("Content-Encoding"))
            length = resp.getheader("Content-Length")
            for k, v in resp.getheaders():
                if k.lower() in HOP_BY_HOP or k.lower() == "content-length":
                    continue
                self.send_header(k, v)
            no_body = self.command == "HEAD" or resp.status in (204, 304) or 100 <= resp.status < 200
            chunked = False
            if no_body:
                if length is not None:
                    self.send_header("Content-Length", length)
            elif length is not None:
                self.send_header("Content-Length", length)
            elif self.request_version == "HTTP/1.0":
                self.close_connection = True      # no chunked encoding: the end of the body is the close
                self.send_header("Connection", "close")
            else:
                self.send_header("Transfer-Encoding", "chunked")
                chunked = True
            self.end_headers()
            if no_body:
                return
            while True:
                data = resp.read1(65536) if length is None else resp.read(65536)
                if not data:
                    break
                if sniff is not None:
                    sniff.feed(data)
                if chunked:
                    self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                else:
                    self.wfile.write(data)
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True      # the client left: closing the upstream ends its generation
        finally:
            conn.close()


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Strata router: one GPU owner for several model servers")
    ap.add_argument("--boot", action="store_true",
                    help="first start after a boot applies the autostart group slot (else the last state)")
    a = ap.parse_args()
    if os.geteuid() == 0:
        print("note: running as root; frontends are still started as", sr.RUN_USER, file=sys.stderr)
    os.makedirs(sr.LOG_DIR, exist_ok=True)
    os.makedirs(sr.RUN_DIR, exist_ok=True)
    _rotate(sr.ROUTER_LOG)
    try:
        router = Router(a.boot)
    except sr.RegistryError as e:
        log(f"registry: {e}")
        sys.exit(2)
    log(f"strata-router {VERSION} starting (pid {os.getpid()}, user {pwd.getpwuid(os.geteuid()).pw_name})")

    def _term(signum, _frame):
        router.stop_evt.set()                      # the monitor loop returns; main() then shuts down

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    # The frontends to start are locked before the ports open. A request that arrives first then waits for its
    # frontend: a load does not start a second one (two started, the second could not bind and that request got
    # a 503: CI run 47241360344), and a GET does not see "not loaded" while it starts (CI run 47247459826).
    starting = [b for b in router.backends.values() if b.enabled and router.lazy(b)]
    for b in starting:
        b.plock.acquire()
    try:
        router.start_listeners()
        while starting:
            b = starting.pop(0)
            try:
                if not router.proc_alive(b):
                    router.spawn(b)
                    b.state = "idle"
            except Exception as e:  # noqa: BLE001
                b.error = str(e)
                log(f"{b.key}: cannot start: {e}")
            finally:
                b.plock.release()
    finally:
        for b in starting:
            b.plock.release()
    router.save_state()
    for k in getattr(router, "_boot_preload", []) or []:
        if k in router.backends:
            threading.Thread(target=router._bg_load, args=(router.backends[k],), daemon=True).start()
    try:
        router.monitor()
    finally:
        router.shutdown()
        log("router stopped")


if __name__ == "__main__":
    main()
