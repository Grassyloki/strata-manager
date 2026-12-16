"""
strata_bench.py -- `test` and `benchmark` for strata_manager.py: one streamed request with timing, and
decode / prefill / long-prompt / requests-at-once tok/s per profile or across models, with the engine's own
figures (prefill, speculative drafts kept, MoE experts found in VRAM) read from the frontend's /metrics.

    python strata_manager.py test flashnext
    python strata_manager.py benchmark glm --profile maya-m --profile maya-l --prompt-tokens 32000

Results are saved as JSON under BENCH_DIR. Standard library only.
"""
from __future__ import annotations

import json
import os
import random
import statistics
import threading
import time
import urllib.error
import urllib.request

import strata_manager as mgr
import strata_registry as sr

TEST_PROMPT = "Briefly explain what a buffer overflow is."
# The lab benches' prompts and settings (temperature 0, thinking off): with --prompt-size 0 the numbers compare
# with the engines' own lab benchmark scripts; by default each comes after BENCH_PROMPT_SIZE tokens of context.
BENCH_PROMPTS = {
    "code": "Write a Python module implementing an LRU cache with TTL expiry, thread safety, and a decorator form. "
            "Include type hints and docstrings.",
    "chat": "Explain, in a few paragraphs, why the sky looks blue at noon and red at sunset.",
    "agent": "You are refactoring a repo. List step by step the shell commands and file edits you would make to "
             "rename the package `foo_utils` to `foo_core` across a Python project with tests, CI config and docs.",
}
NO_THINK = {"temperature": 0, "reasoning_effort": "none",
            "chat_template_kwargs": {"thinking_mode": "chat", "enable_thinking": False}}
BENCH_RUNS, BENCH_COLD, BENCH_MAX_TOKENS = 2, 1, 400     # hot runs, cold runs before them
BENCH_PROMPT_SIZE = 8000          # tokens of context before each class's prompt (0: the lab prompts alone)


# =============================================================================
# ONE REQUEST
# =============================================================================
def _stream_chat(port: int, model: str, prompt: str, max_tokens: int, timeout: float = 3600,
                 extra: dict | None = None) -> dict:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "stream": True,
                       "stream_options": {"include_usage": True}, **(extra or {})}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", **mgr._api_headers()})
    start = time.monotonic()
    times, text, think, usage = [], [], [], {}
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error", {}).get("message")
        except ValueError:
            msg = e.reason
        raise RuntimeError(f"HTTP {e.code}: {msg}")
    with r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            pl = line[5:].strip()
            if pl == "[DONE]":
                break
            try:
                obj = json.loads(pl)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    times.append(time.monotonic())
                    if d.get("content"):
                        text.append(d["content"])
                    if d.get("reasoning_content"):
                        think.append(d["reasoning_content"])
    return {"times": times, "start": start, "ttft": (times[0] - start) if times else 0.0,
            "text": "".join(text), "reasoning": "".join(think), "usage": usage}


def _decode_tps(res: dict) -> float:
    """Generated tokens per second after the first token: the usage count when the server reports one
    (a chunk can carry several tokens with speculative decoding), else the streamed chunks."""
    t = res["times"]
    if len(t) < 2:
        return 0.0
    n = int((res.get("usage") or {}).get("completion_tokens") or 0) or len(t)
    return (n - 1) / max(1e-6, t[-1] - t[0])


def cmd_test(args):
    reg = mgr._reg()
    key, prof = mgr._target(reg, args.model)
    m = reg["models"][key]
    st = mgr._need_router()
    if st["router"]["owner"] != key:
        print(f"  {key} is not loaded: this request loads it first (owner now: {st['router']['owner'] or 'none'})")
    name = sr.request_name(key, m, prof)
    print(f"  POST :{m['port']}/v1/chat/completions  model {name}  max_tokens {args.max_tokens}\n")
    try:
        res = _stream_chat(m["port"], name, args.prompt or TEST_PROMPT, args.max_tokens)
    except (RuntimeError, OSError) as e:
        mgr._die(str(e))
    if res["reasoning"]:
        print("  [thinking] " + res["reasoning"][:400].replace("\n", " ") + ("..." if len(res["reasoning"]) > 400 else ""))
    print("  " + (res["text"][:1500] or "(no content)").replace("\n", "\n  "))
    u = res["usage"]
    print(f"\n  first token {res['ttft']:.2f}s   decode {_decode_tps(res):.1f} tok/s"
          + (f"   tokens: prompt {u.get('prompt_tokens')} / completion {u.get('completion_tokens')}" if u else ""))


# =============================================================================
# THE ENGINE'S OWN FIGURES
# =============================================================================
# Every frontend (Strata, Maya) keeps a row per finished request in its GET /metrics `requests` (newest first, the
# last 12; `?requests=all` every one kept): the prompt and decode times, the prompt tokens reused from its cache,
# the speculative drafts offered and kept, and `hit_rate`, the share of routed MoE experts found in VRAM (null when
# the engine does not count it, e.g. DeepSeek's ds4 engine).
def _engine_doc(port: int, all_requests: bool = False) -> dict | None:
    """The model's frontend /metrics, through its public port (None: no answer, or no request rows)."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/metrics" + ("?requests=all" if all_requests else ""),
                                 headers=mgr._api_headers())
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            doc = json.loads(r.read())
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("requests"), list) \
            or not isinstance((doc.get("totals") or {}).get("requests"), int):
        return None
    return doc


def _match_rows(new: list[dict], results: list[dict]) -> list[dict] | None:
    """The rows of `results`' requests among the `new` ones. The rows carry no client request id: when only ours
    finished, all of them; when other clients' did too, the rows whose prompt and answer token counts match ours
    (None: one of ours has no such row)."""
    if len(new) == len(results):
        return list(new)
    free, out = list(new), []
    for res in results:
        u = res.get("usage") or {}
        c, p = u.get("completion_tokens"), u.get("prompt_tokens")
        hit = next((r for r in free if c is not None and r.get("output_tokens") == c
                    and (p is None or p in (r.get("prompt_total"), r.get("prompt_tokens")))), None)
        if hit is None:
            return None
        free.remove(hit)
        out.append(hit)
    return out


def _row_figures(row: dict) -> dict:
    """One request row's prefill tok/s (the prompt tokens read, not those reused from the cache), decode tok/s,
    drafts offered and kept, and VRAM hit rate (None: the engine did not report it)."""
    read = row.get("prompt_read")
    if read is None:
        read = (row.get("prompt_tokens") or 0) - (row.get("reused") or 0)
    pm = row.get("prompt_ms")
    prefill = row.get("prefill_tok_s") or (round(read / (pm / 1000), 1) if pm and read > 0 else None)
    return {"prompt_read": read, "reused": row.get("reused"), "prefill_tps": prefill,
            "decode_tps": row.get("decode_tok_s"), "drafts_offered": row.get("drafts_offered"),
            "drafts_accepted": row.get("drafts_accepted"), "vram_hit": row.get("hit_rate"),
            "pcie_share": row.get("pcie_share")}


def _engine_summary(rows: list[dict]) -> dict | None:
    """Rows' figures together: prefill and decode tok/s (medians), drafts kept of offered (summed), VRAM hit
    rate and PCIe share (means). A test's several runs are summed up from all their rows at once."""
    if not rows:
        return None
    f = [_row_figures(r) for r in rows]

    def med(k):
        v = [x[k] for x in f if x[k]]
        return round(statistics.median(v), 2) if v else None

    def mean(k):
        v = [x[k] for x in f if x[k] is not None]
        return round(statistics.fmean(v), 4) if v else None

    reported = [x for x in f if x["drafts_offered"] is not None]
    off = sum(x["drafts_offered"] or 0 for x in reported)
    acc = sum(x["drafts_accepted"] or 0 for x in reported)
    return {"requests": len(f), "prefill_tps": med("prefill_tps"), "decode_tps": med("decode_tps"),
            "prompt_read": sum(x["prompt_read"] for x in f),
            "drafts_offered": off if reported else None, "drafts_accepted": acc if reported else None,
            "draft_accept": round(acc / off, 4) if off else None,
            "vram_hit": mean("vram_hit"), "pcie_share": mean("pcie_share")}


class _EngineTap:
    """The engine rows of the benchmark's own requests: mark() before sending, rows() after they finished
    takes the rows the frontend added meanwhile. `on` is False when the frontend has no request rows."""
    WAIT_S = 5.0                         # a row lands just after the stream's end: wait for it this long

    def __init__(self, port: int):
        self.port = port
        doc = _engine_doc(port)
        self.on = doc is not None
        self.n0 = doc["totals"]["requests"] if doc else 0
        self.misses = 0

    def mark(self) -> None:
        doc = _engine_doc(self.port) if self.on else None
        if doc:
            self.n0 = doc["totals"]["requests"]

    def rows(self, results: list[dict]) -> list[dict] | None:
        if not self.on:
            return None
        deadline = time.monotonic() + self.WAIT_S
        while True:
            doc = _engine_doc(self.port)
            delta = (doc["totals"]["requests"] - self.n0) if doc else -1
            if delta >= len(results) or time.monotonic() > deadline:
                break
            time.sleep(0.1)
        rows = None
        if doc and delta >= len(results):
            if delta > len(doc["requests"]):
                doc = _engine_doc(self.port, all_requests=True) or doc
            rows = _match_rows(doc["requests"][:delta], results)
        if rows is None:
            self.misses += 1
        self.n0 = doc["totals"]["requests"] if doc else self.n0
        return rows


# =============================================================================
# THE TABLE
# =============================================================================
def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def _f(x: float | None, digits: int) -> str:
    return "-" if not x else f"{x:.{digits}f}"


def _tok(n: int | None) -> str:
    """A token count that fits its column: 3990, 31.2K, 200K."""
    if not n:
        return "-"
    return str(n) if n < 10000 else f"{n / 1000:.1f}K" if n < 100000 else f"{n / 1000:.0f}K"


_ctx = mgr._ctx_label


def _k(n: int) -> str:
    return f"{n // 1000}K" if n >= 1000 else str(n)


class _Table:
    """A box-drawn table printed as it goes (the benchmark's runs show up while it runs): open() draws the top and
    the header, row() a line of cells, note() a line across the whole table (a model's title, a skip, an error),
    close() the bottom. Rules between rows and notes are drawn as needed. `cols`: (name, unit, width, align)."""

    def __init__(self, cols: list[tuple[str, str, int, str]], indent: int = 4):
        self.cols, self.ind, self.last = cols, " " * indent, None

    def _rule(self, left: str, joint: str, right: str) -> str:
        return self.ind + left + joint.join("─" * (w + 2) for _, _, w, _ in self.cols) + right

    def _line(self, cells: list[str]) -> str:
        return self.ind + "│" + "│".join(f" {str(c):{a}{w}} " for c, (_, _, w, a) in zip(cells, self.cols)) + "│"

    def open(self) -> None:
        print(self._rule("┌", "┬", "┐"))
        print(self._line([c[0] for c in self.cols]))
        if any(c[1] for c in self.cols):
            print(self._line([c[1] for c in self.cols]))
        self.last = "header"

    def row(self, cells: list[str]) -> None:
        if self.last == "header":
            print(self._rule("├", "┼", "┤"))
        elif self.last == "note":
            print(self._rule("├", "┬", "┤"))
        print(self._line(cells), flush=True)
        self.last = "row"

    def note(self, text: str) -> None:
        if self.last in ("header", "row"):
            print(self._rule("├", "┴", "┤"))
        inner = sum(w + 3 for _, _, w, _ in self.cols) - 3
        print(f"{self.ind}│ {text:<{inner}} │", flush=True)
        self.last = "note"

    def close(self) -> None:
        if self.last:
            print(self._rule("└", "─" if self.last == "note" else "┴", "┘"))
        self.last = None


# The benchmark's columns: the run table shows each request as it ends, the results table their medians.
BENCH_COLS = [("test", "", 13, "<"), ("run", "", 5, "<"), ("prompt", "tok", 6, ">"), ("answer", "tok", 6, ">"),
              ("1st tok", "s", 7, ">"), ("prefill", "tok/s", 7, ">"), ("decode", "tok/s", 6, ">"),
              ("total", "tok/s", 6, ">"), ("drafts", "kept", 6, ">"), ("VRAM", "hit", 6, ">")]
BENCH_LEGEND = [
    ("prefill", "prompt tokens the engine read a second (not those it reused from its cache)"),
    ("decode", "a request's tok/s after its first token (per stream when several run at once)"),
    ("total", "all the streams' tok/s together, when several run at once"),
    ("drafts", "speculative draft tokens accepted, of those offered"),
    ("VRAM hit", "routed MoE experts found in VRAM (the expert cache's hit rate)"),
    ("-", "not reported: no drafter, or an engine that does not count expert hits (DeepSeek's ds4)"),
]


def _rec_cells(test: str, run: str, r: dict) -> list[str]:
    e = r.get("engine") or {}
    return [test, run, _tok(r.get("prompt_tokens")), _tok(r.get("output_tokens")), _f(r.get("ttft"), 2),
            _f(r.get("prefill_tps"), 0), _f(r.get("decode_tps"), 1), _f(r.get("total_tps"), 1),
            _pct(e.get("draft_accept")), _pct(e.get("vram_hit"))]


# =============================================================================
# PROMPTS
# =============================================================================
# Each test's prompt is its task after --prompt-size tokens of matching material (a module to read, an observer's
# notes, a repo's file list and grep output, a maintenance log for the long prompts), so prefill reads a real prompt
# and decode runs at that depth. Varied, not repeated: repeated filler lets lookup/speculative decoding copy from the
# prompt and inflates decode speed. A random first line makes each run's prompt new, so no prefix cache answers it.
_TASKS = {**BENCH_PROMPTS,
          "log": "Which three of these records look most serious, and why? Answer in one short paragraph."}
_INTRO = {
    "code": "Here is a module from the codebase you are working in, for context:\n\n```python\n",
    "chat": "Here are field notes from a network of sky observers, for context:\n\n",
    "agent": "Here is the repository you are working in: its files, then where the old name appears.\n\n",
    "log": "A log export. Each line is one maintenance record.\n",
}
_OUTRO = {"code": "```\n\n", "chat": "\n", "agent": "\n", "log": "\n"}
_CHARS_PER_TOKEN = {"code": 3.33, "chat": 3.04, "agent": 3.05, "log": 2.5}    # measured with a Qwen tokenizer
_W = {
    "noun": ["order", "invoice", "shipment", "customer", "ledger", "sku", "warehouse", "batch", "payment", "refund",
             "coupon", "account", "session", "report", "carrier", "pallet", "quote", "supplier", "tariff", "return"],
    "verb": ["load", "fetch", "validate", "compute", "normalize", "merge", "apply", "reconcile", "export", "parse",
             "sync", "render", "split", "price", "route", "audit", "archive", "allocate", "settle", "retry"],
    "type": ["int", "str", "float", "bool", "dict[str, int]", "list[str]", "Decimal", "datetime", "bytes"],
    "site": ["Kiruna", "Tromso", "Lhasa", "Quito", "Perth", "Reykjavik", "Nairobi", "Ushuaia", "Hilo", "Oulu",
             "Leh", "Atacama", "Svalbard", "Darwin", "Yakutsk", "Punta Arenas"],
    "sky": ["deep blue", "pale blue", "milky white", "salmon pink", "orange", "crimson", "violet", "steel grey",
            "golden", "turquoise", "lavender", "dusky red"],
    "event": ["a halo around the sun", "crepuscular rays", "a green flash", "thin cirrus", "haze from distant fires",
              "a sun dog on the left", "noctilucent clouds", "a clear, dry air mass", "dust over the horizon",
              "the belt of Venus", "a rainbow fragment", "contrails spreading slowly"],
    "mod": ["io", "cache", "dates", "text", "retry", "paths", "config", "hashing", "net", "json_tools", "units",
            "logging", "env", "timing", "validators", "money"],
    "doc": ["install", "usage", "api", "changelog", "faq", "migration", "contributing", "design"],
    "unit": ["pump", "valve", "boiler", "chiller", "compressor", "fan", "heater", "sensor", "relay", "inverter",
             "turbine", "gearbox", "conveyor", "press", "mixer", "filter"],
    "where": ["north yard", "east wing", "dock 4", "line 7", "the roof", "basement B", "hall 2", "the annex"],
    "who": ["Adaeze", "Bjorn", "Chen", "Dalia", "Emeka", "Farah", "Goran", "Hana", "Ivo", "Jun", "Kalani", "Lior"],
    "what": ["reported a pressure drop", "tripped its breaker", "ran hot", "logged a vibration spike",
             "was serviced", "failed a self-test", "came back online", "drew excess current",
             "missed a heartbeat", "was recalibrated", "leaked coolant", "passed inspection"],
}


def _ctx_code(rng, n: int) -> str:
    w = rng.choice
    noun, verb = w(_W["noun"]), w(_W["verb"])
    if n % 6 == 0:
        return (f"\nclass {noun.title()}{w(['Store', 'Service', 'Repo', 'Client', 'Book'])}{n}:\n"
                f'    """Keeps {noun}s for the {w(_W["noun"])} pipeline (#{rng.randint(100, 9999)})."""\n\n'
                f"    def __init__(self, limit: int = {rng.randint(8, 4096)}, ttl: float = {rng.uniform(1, 600):.1f}):\n"
                f"        self.limit, self.ttl = limit, ttl\n        self._{noun}s: dict = {{}}\n\n")
    a, b = w(_W["noun"]), w(_W["noun"])
    return (f"def {verb}_{noun}_{n}({a}_id: int, {b}: {w(_W['type'])}, *, strict: bool = {w(['True', 'False'])}) -> dict:\n"
            f'    """{verb.title()} the {noun} of a {a}, checking {b} first; {rng.randint(1, 99)} at most."""\n'
            f"    if {a}_id <= {rng.randint(0, 999)} and strict:\n"
            f"        raise ValueError(f\"{a} {{{a}_id}}: below the {w(_W['noun'])} floor\")\n"
            f"    rows = [r for r in _{w(_W['noun'])}_rows({a}_id) if r.get(\"{b}\") != {rng.randint(0, 500)}]\n"
            f"    total = sum(r[\"{w(['amount', 'weight', 'qty', 'cost'])}\"] * {rng.uniform(0.5, 3):.3f} for r in rows)\n"
            f"    return {{\"{noun}\": {a}_id, \"rows\": len(rows), \"total\": round(total, {rng.randint(0, 4)})}}\n\n")


def _ctx_chat(rng, n: int) -> str:
    w = rng.choice
    return (f"Note {n}, {w(_W['site'])}, {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d} local: sun "
            f"{rng.uniform(-6, 89):.1f} degrees above the horizon, humidity {rng.randint(5, 99)}%, visibility "
            f"{rng.randint(1, 160)} km. The zenith looked {w(_W['sky'])} and the horizon {w(_W['sky'])}; "
            f"{w(['we also saw', 'the observer logged', 'a photo shows', 'two people reported'])} {w(_W['event'])}. "
            f"Aerosol depth {rng.uniform(0.01, 1.2):.2f}, pressure {rng.randint(940, 1040)} hPa.\n")


def _ctx_agent(rng, n: int) -> str:
    w = rng.choice
    mod, line = w(_W["mod"]), rng.randint(1, 900)
    if n % 4 == 0:
        return f"git ls-files: {w(['src/foo_utils', 'tests', 'docs', 'scripts', 'examples'])}/{mod}_{n}.{w(['py', 'md', 'toml', 'yml'])}\n"
    path = w([f"src/app/{mod}_{n}.py", f"tests/test_{mod}_{n}.py", f"docs/{w(_W['doc'])}.md",
              f"scripts/{w(_W['verb'])}_{n}.py", ".github/workflows/ci.yml", "pyproject.toml"])
    hit = w([f"from foo_utils.{mod} import {w(_W['verb'])}_{w(_W['noun'])}",
             f"import foo_utils.{mod} as {mod}_{n % 7}",
             f"    result = foo_utils.{mod}.{w(_W['verb'])}({w(_W['noun'])}_id={rng.randint(1, 999)})",
             f"See `foo_utils.{mod}` for the {w(_W['noun'])} helpers.",
             f'    "foo_utils.{mod}": ">={rng.randint(0, 3)}.{rng.randint(0, 20)}",',
             f"        run: python -m foo_utils.{mod} --check {w(_W['noun'])}"])
    return f"grep -rn foo_utils: {path}:{line}: {hit}\n"


def _ctx_log(rng, n: int) -> str:
    w = rng.choice
    return (f"Record {n}: at {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d} the {w(_W['unit'])} in "
            f"{w(_W['where'])} {w(_W['what'])} ({rng.uniform(1, 999):.1f} units); {w(_W['who'])} filed ticket "
            f"{rng.randint(10000, 99999)}.\n")


_CTX = {"code": _ctx_code, "chat": _ctx_chat, "agent": _ctx_agent, "log": _ctx_log}


def _bench_prompt(kind: str, size: int, seed: int | None = None) -> str:
    """The task of `kind` after about `size` tokens of its material (size 0: the short lab prompt alone)."""
    if size <= 0:
        return _TASKS[kind]
    rng = random.Random(seed if seed is not None else time.time_ns())
    want = size * _CHARS_PER_TOKEN[kind]
    parts = [f"(run {rng.getrandbits(64):016x})\n" + _INTRO[kind]]
    n, chars = 0, len(parts[0])
    while chars < want:
        n += 1
        parts.append(_CTX[kind](rng, n))
        chars += len(parts[-1])
    return "".join(parts) + _OUTRO[kind] + _TASKS[kind]


def _fit_prompt_size(size: int, context: int | None, max_tokens: int) -> int:
    """The class prompts' size, cut to fit the context with their answer (and ~10% for the token estimate)."""
    if size > 0 and context and size * 1.1 + max_tokens + 200 > context:
        return max(0, int((context - max_tokens - 200) / 1.1))
    return size


# =============================================================================
# RUNS
# =============================================================================
def _record(res: dict, rows: list[dict] | None) -> dict:
    """One request's figures: its tokens, first-token wait, decode tok/s (measured here), and the engine's own
    (prefill tok/s, drafts, VRAM hits) when its row was found. `_rows` (the raw rows) is dropped by _round."""
    u = res["usage"] or {}
    e = _engine_summary(rows or [])
    return {"prompt_tokens": int(u.get("prompt_tokens") or 0),
            "output_tokens": int(u.get("completion_tokens") or len(res["times"])),
            "ttft": round(res["ttft"], 3), "prefill_tps": (e or {}).get("prefill_tps"),
            "decode_tps": round(_decode_tps(res), 2), **({"engine": e, "_rows": rows} if e else {})}


def _median_record(recs: list[dict]) -> dict | None:
    """Runs' records in one: the median of each number they all have; the engine figures from all their rows."""
    if not recs:
        return None
    out = {}
    for k, v in recs[0].items():
        vals = [r.get(k) for r in recs]
        if isinstance(v, (int, float)) and not isinstance(v, bool) \
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals):
            m = statistics.median(vals)
            out[k] = int(m) if all(isinstance(x, int) for x in vals) else round(m, 3)
    eng = _engine_summary([row for r in recs for row in r.get("_rows") or []])
    if eng:
        out["engine"] = eng
        out["prefill_tps"] = eng.get("prefill_tps") or out.get("prefill_tps")
    return out


def _round(table: _Table, test: str, cold: int, hot: int, once) -> dict:
    """One test: `cold` runs first (shown, not in the result: they warm the engine and its expert cache for this
    kind of prompt), then `hot` runs, whose median is the result. Each run sends a new prompt of the same kind, so
    a hot run is not answered from the prompt cache."""
    colds, hots = [], []
    for i in range(cold):
        colds.append(once())
        table.row(_rec_cells(test, "cold" if cold == 1 else f"cold{i + 1}", colds[-1]))
    for i in range(max(1, hot)):
        hots.append(once())
        table.row(_rec_cells(test, f"hot {i + 1}", hots[-1]))
    out = {**_median_record(hots), "runs": hots, **({"cold": _median_record(colds)} if colds else {})}
    for r in colds + hots:
        r.pop("_rows", None)
    return out


def _bench_one(port: int, model: str, runs: int, max_tokens: int, prompt_tokens: list[int], extra: dict,
               context: int | None, long_max_tokens: int, tap: _EngineTap | None, table: _Table,
               prompt_size: int, cold: int) -> dict:
    out = {"rounds": {}, "long": []}

    def request(prompt: str, n: int) -> dict:
        if tap:
            tap.mark()
        res = _stream_chat(port, model, prompt, n, extra=extra)
        return _record(res, tap.rows([res]) if tap else None)

    for cls in BENCH_PROMPTS:
        out["rounds"][cls] = _round(table, cls, cold, runs,
                                    lambda: request(_bench_prompt(cls, prompt_size), max_tokens))
    for want in prompt_tokens:
        # ~10% headroom: the filler's token estimate is rough, and the answer needs room too.
        if context and want * 1.1 + long_max_tokens > context:
            table.note(f"~{_k(want)} prompt: skipped (longer than the context, {context} tokens)")
            out["long"].append({"want": want, "skipped": f"context {context}"})
            continue

        def long_once() -> dict:
            r = request(_bench_prompt("log", want), long_max_tokens)
            r["client_prefill_tps"] = round(r["prompt_tokens"] / max(1e-6, r["ttft"]), 1)
            r["prefill_tps"] = r["prefill_tps"] or r["client_prefill_tps"]     # no engine row: from the first token
            return r

        out["long"].append({"want": want, **_round(table, f"~{_k(want)} prompt", cold, runs, long_once)})
    return out


def _bench_concurrent(port: int, model: str, clients: int, max_tokens: int, extra: dict,
                      tap: _EngineTap | None, prompt_size: int) -> dict:
    """`clients` requests sent at the same moment (distinct prompts, so no shared prefix): combined output
    tok/s over the wall time from the first send to the last token, each stream's decode rate, first-token waits."""
    classes = list(BENCH_PROMPTS)
    res: list = [None] * clients
    gate = threading.Barrier(clients)

    def one(i: int) -> None:
        prompt = _bench_prompt(classes[i % len(classes)], prompt_size)
        if prompt_size <= 0:              # the lab prompts are the same each time: a tag keeps them apart
            prompt = f"[{os.urandom(4).hex()}] " + prompt
        gate.wait()
        try:
            res[i] = _stream_chat(port, model, prompt, max_tokens, extra=extra)
        except (RuntimeError, OSError) as e:
            res[i] = e

    if tap:
        tap.mark()
    th = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(clients)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    errs = [r for r in res if isinstance(r, BaseException)]
    if errs:
        raise RuntimeError(f"{len(errs)} of {clients} requests failed: {errs[0]}")
    t0 = min(r["start"] for r in res)
    t1 = max((r["times"][-1] if r["times"] else r["start"]) for r in res)
    toks = [int((r["usage"] or {}).get("completion_tokens") or len(r["times"])) for r in res]
    ins = [int((r["usage"] or {}).get("prompt_tokens") or 0) for r in res]
    ttft = sorted(r["ttft"] for r in res)
    rows = tap.rows(res) if tap else None
    e = _engine_summary(rows or [])
    return {"clients": clients, "tokens": sum(toks), "wall_s": round(t1 - t0, 2),
            "total_tps": round(sum(toks) / max(1e-6, t1 - t0), 2),
            "decode_tps": round(statistics.median(_decode_tps(r) for r in res), 2),
            "slowest_stream_tps": round(min(_decode_tps(r) for r in res), 2),
            "prompt_tokens": int(statistics.median(ins)), "output_tokens": int(statistics.median(toks)),
            "ttft": round(statistics.median(ttft), 3), "ttft_max": round(ttft[-1], 2),
            "prefill_tps": (e or {}).get("prefill_tps"), **({"engine": e, "_rows": rows} if e else {})}


def _models_doc() -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{mgr._router_port()}/v1/models", headers=mgr._api_headers())
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return {}


def cmd_benchmark(args):
    reg = mgr._reg()
    targets = [mgr._target(reg, x) for x in args.model]
    keys = [k for k, _ in targets]
    if args.profile and len(keys) > 1:
        mgr._die("--profile goes with one model; for several models each runs its current profile")
    st = mgr._need_router()
    plan = []                                                  # (key, profile)
    for key, named in targets:
        m = reg["models"][key]
        for p in args.profile or [named or st["models"][key]["profile"]]:
            if p not in m["profiles"]:
                mgr._die(f"{key} has no profile {p!r}")
            plan.append((key, p))
    orig = {key: st["models"][key]["profile"] for key in keys}
    extra = {} if args.thinking else NO_THINK
    results = {}
    try:
        for key, p in plan:
            m = reg["models"][key]
            # one model: its profiles; several: the models (key/profile when one model comes up twice)
            label = p if len(set(keys)) == 1 else key if len(plan) == len(set(keys)) else f"{key}/{p}"
            print(f"\n  == {key} / {p} ==")
            cur = (mgr._status() or {}).get("models", {}).get(key, {})
            if not cur.get("enabled"):
                mgr._ctl("enable", model=key, profile=p)
            elif cur.get("profile") != p:
                print(f"    restarting with profile {p}")
                mgr._ctl("restart", model=key, profile=p)
            t0 = time.time()
            mgr._ctl("load", model=key)
            print(f"    loaded ({time.time() - t0:.0f}s)")
            name = sr.model_names(key, m)[0]
            ctx = next((e.get("context_length") for e in _models_doc().get("data", []) if e.get("id") == name), None)
            par = (mgr._status() or {}).get("models", {}).get(key, {})
            par = {"asked": par.get("parallel_running") or par.get("parallel"),
                   "engine": (par.get("live") or {}).get("parallel")}
            print(f"    requests at once: {par['asked']}" + (f" (engine took {par['engine']})" if par["engine"] else ""))
            table = _Table(BENCH_COLS)
            size = _fit_prompt_size(args.prompt_size, ctx, args.max_tokens)
            try:
                if size != args.prompt_size:
                    print(f"    prompts cut to ~{_k(size)} tokens to fit the context ({ctx})")
                tap = _EngineTap(m["port"])
                if not tap.on:
                    print("    (its frontend's /metrics has no request rows: no engine prefill, draft or VRAM figures)")
                table.open()
                r = {"rounds": {}, "long": []}
                if not args.no_decode:
                    r = _bench_one(m["port"], name, args.runs, args.max_tokens, args.prompt_tokens, extra, ctx,
                                   args.long_max_tokens, tap, table, size, args.cold)
                if args.concurrency:
                    r["concurrency"] = [
                        _round(table, f"{c} at once", args.cold, args.runs,
                               lambda c=c: _bench_concurrent(m["port"], name, c, args.max_tokens, extra, tap, size))
                        for c in args.concurrency]
                table.close()
                r.update({"model": key, "profile": p, "weights": sr.profile_weights(reg, key, p),
                          "quant": sr.profile_quant(reg, key, p), "context": ctx,
                          "parallel": par, "prompt_size": size})
                if tap.misses:
                    print(f"    {tap.misses} run(s) without engine figures: other clients' requests finished "
                          "alongside and none matched")
                    r["engine_misses"] = tap.misses
                results[label] = r
            except (RuntimeError, OSError) as e:
                table.close()
                print(f"    FAILED: {e}")
                results[label] = {"model": key, "profile": p, "context": ctx, "parallel": par, "error": str(e)}
    finally:
        for key, p0 in orig.items():
            cur = (mgr._status() or {}).get("models", {}).get(key, {}).get("profile")
            if cur and cur != p0:
                print(f"\n  back to profile {p0} for {key}")
                mgr._ctl("restart", model=key, profile=p0)
    _print_results(results, args)
    os.makedirs(sr.BENCH_DIR, exist_ok=True)
    path = os.path.join(sr.BENCH_DIR, f"{'+'.join(dict.fromkeys(keys))}-{time.strftime('%Y%m%d-%H%M%S')}.json")
    sr.write_json(path, {"models": keys, "time": int(time.time()), "runs": args.runs, "cold": args.cold,
                         "max_tokens": args.max_tokens, "prompt_size": args.prompt_size,
                         "prompt_tokens": args.prompt_tokens, "long_max_tokens": args.long_max_tokens,
                         "concurrency": args.concurrency, "thinking": args.thinking, "results": results})
    mgr._chown_run_user(path)
    print(f"\n  saved {path}")


def _result_rows(r: dict) -> list[list[str] | str]:
    """One model's (or profile's) rows of the results table: per test its cold run and its hot runs' median
    (the prompt classes, the long prompts, the requests-at-once levels); a str is a note across the table."""
    rounds = list((r.get("rounds") or {}).items())
    rounds += [(f"~{_k(x['want'])} prompt", x) for x in r.get("long", [])]
    rounds += [(f"{x['clients']} at once", x) for x in r.get("concurrency", [])]
    out: list[list[str] | str] = []
    for test, rd in rounds:
        if rd.get("skipped"):
            out.append(f"{test}: skipped (longer than the context)")
            continue
        if rd.get("cold"):
            out.append(_rec_cells(test, "cold", rd["cold"]))
        out.append(_rec_cells(test, "hot", rd))
    return out


def _print_results(results: dict, args) -> None:
    """All the results in one table: a title line per model (or profile), then each test's cold and hot rows."""
    if not results:
        return
    runs = max(1, args.runs)
    print(f"\n  results: hot = median of {runs} run{'s' if runs > 1 else ''}"
          + (f" after {args.cold} cold" if args.cold else "") + ", "
          + (f"~{_k(args.prompt_size)}-token prompts (context, then the task), " if args.prompt_size > 0
             else "the short lab prompts, ")
          + f"{args.max_tokens} tokens an answer"
          + (f" ({args.long_max_tokens} after a long prompt)" if args.prompt_tokens else "")
          + (", thinking on" if args.thinking else ", temperature 0, thinking off"))
    table = _Table(BENCH_COLS, indent=2)
    table.open()
    for lab, r in results.items():
        ctx, par = r.get("context"), (r.get("parallel") or {}).get("asked")
        title = " · ".join(x for x in (lab if lab == r.get("model") else f"{r.get('model')} / {r.get('profile')}",
                                       " ".join(x for x in (r.get("weights"), r.get("quant")) if x),
                                       f"context {_ctx(ctx)}" if ctx else "",
                                       f"{par} requests at once" if par else "") if x)
        table.note(title + (f"   FAILED: {r['error']}" if r.get("error") else ""))
        for row in _result_rows(r):
            if isinstance(row, str):
                table.note(row)
            else:
                table.row(row)
    table.close()
    for k, v in BENCH_LEGEND:
        print(f"  {k:<9} {v}")


# =============================================================================
# CLI
# =============================================================================
def add_parsers(sub) -> None:
    s = sub.add_parser("test", help="one streamed request with timing (loads the model if needed)")
    s.add_argument("model", help="a model, or a profile's own name")
    s.add_argument("--prompt")
    s.add_argument("--max-tokens", type=int, default=400)
    s.set_defaults(fn=cmd_test)
    s = sub.add_parser("benchmark", help="decode, prefill and long-context tok/s, per profile or across models")
    s.add_argument("model", nargs="+", help="one model (with --profile), or several to compare; a profile's own "
                                            "name benchmarks that profile")
    s.add_argument("--profile", action="append", help="benchmark this profile (repeatable; default: the running one)")
    s.add_argument("--runs", type=int, default=BENCH_RUNS, help=f"hot runs per test (default {BENCH_RUNS})")
    s.add_argument("--cold", "--warmup", dest="cold", type=int, default=BENCH_COLD,
                   help=f"cold runs before each test's hot ones: shown, not in its result (default {BENCH_COLD})")
    s.add_argument("--max-tokens", type=int, default=BENCH_MAX_TOKENS)
    s.add_argument("--prompt-size", type=int, default=BENCH_PROMPT_SIZE, metavar="TOKENS",
                   help=f"the code/chat/agent prompts' size: that many tokens of context (a module, notes, a repo's "
                        f"grep output) before the task (default {BENCH_PROMPT_SIZE}; 0: the short lab prompts)")
    s.add_argument("--prompt-tokens", type=int, action="append", default=[],
                   help="also time a prompt about this long: prefill, then decode at that depth (repeatable; "
                        "sizes past a model's context are skipped)")
    s.add_argument("--long-max-tokens", type=int, default=128, help="tokens generated after each long prompt")
    s.add_argument("--thinking", action="store_true", help="leave thinking and sampling at the model's defaults")
    s.add_argument("--concurrency", type=int, action="append", default=[], metavar="N",
                   help="also send N requests at once: combined and per-stream tok/s, first-token wait "
                        "(repeatable, e.g. --concurrency 1 --concurrency 2)")
    s.add_argument("--no-decode", action="store_true", help="skip the one-request code/chat/agent runs")
    s.set_defaults(fn=cmd_benchmark)
