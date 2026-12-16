"""The benchmark's engine figures: prefill, decode, drafts kept and VRAM hit rate from the frontends' /metrics rows."""
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_logic  # noqa: E402,F401  -- sets up the sandbox (STRATA_MGR_* in a temp folder) before the imports below
import strata_manager as sm  # noqa: E402
import strata_bench as sb  # noqa: E402


def row(out, prompt=50, **kw):
    """A /metrics request row like Strata's (Maya's has prefill_tok_s and no prompt_read)."""
    return {"prompt_tokens": prompt, "prompt_total": prompt, "reused": 0, "prompt_read": None,
            "output_tokens": out, "prompt_ms": 100.0, "decode_ms": 1000.0, "decode_tok_s": 40.0,
            "hit_rate": None, "pcie_share": None, "drafts_offered": None, "drafts_accepted": None, **kw}


def res(out, prompt=50):
    return {"usage": {"prompt_tokens": prompt, "completion_tokens": out}}


class FiguresTests(unittest.TestCase):
    def test_row_figures(self):
        f = sb._row_figures(row(10, prompt=1000, reused=200, prompt_ms=400.0, hit_rate=0.95,
                                drafts_offered=60, drafts_accepted=45))
        self.assertEqual(f["prompt_read"], 800)                 # the cache's tokens are not prefill
        self.assertEqual(f["prefill_tps"], 2000.0)
        self.assertEqual((f["vram_hit"], f["drafts_offered"], f["drafts_accepted"]), (0.95, 60, 45))
        # Strata's prompt_read is the tokens read (without the reused ones); Maya says its own rate
        self.assertEqual(sb._row_figures(row(10, prompt=1000, reused=200, prompt_read=300))["prefill_tps"], 3000.0)
        self.assertEqual(sb._row_figures(row(10, prefill_tok_s=123.4))["prefill_tps"], 123.4)
        self.assertIsNone(sb._row_figures(row(10, reused=50))["prefill_tps"], "all from the cache: no rate")
        self.assertIsNone(sb._row_figures(row(10, prompt_ms=None))["prefill_tps"])

    def test_summary(self):
        s = sb._engine_summary([row(10, hit_rate=0.9, drafts_offered=100, drafts_accepted=70, decode_tok_s=30.0),
                                row(10, hit_rate=1.0, drafts_offered=50, drafts_accepted=20, decode_tok_s=50.0)])
        self.assertEqual((s["drafts_offered"], s["drafts_accepted"], s["draft_accept"]), (150, 90, 0.6))
        self.assertEqual((s["vram_hit"], s["decode_tps"], s["prefill_tps"]), (0.95, 40.0, 500.0))
        s = sb._engine_summary([row(10), row(10)])              # no drafter, no hit counts (ds4)
        self.assertEqual((s["drafts_offered"], s["draft_accept"], s["vram_hit"]), (None, None, None))
        s = sb._engine_summary([row(10, drafts_offered=0, drafts_accepted=0)])
        self.assertEqual((s["drafts_offered"], s["draft_accept"]), (0, None))
        self.assertIsNone(sb._engine_summary([]))

    def test_median_record_pools_the_runs_rows(self):
        def rec(rows):
            return sb._record({**res(10), "times": [], "ttft": 0.0}, rows)
        a = rec([row(10, hit_rate=0.8, drafts_offered=10, drafts_accepted=5)])
        b = rec([row(10, hit_rate=1.0, drafts_offered=30, drafts_accepted=25)] * 3)
        m = sb._median_record([a, b, rec(None)])["engine"]
        self.assertEqual((m["requests"], m["drafts_offered"], m["drafts_accepted"], m["draft_accept"]),
                         (4, 100, 80, 0.8))
        self.assertEqual(m["vram_hit"], 0.95, "each request counts once")

    def test_match_rows(self):
        ours = [res(400), res(380)]
        self.assertEqual(len(sb._match_rows([row(1), row(2)], ours)), 2, "only ours finished: all of them")
        foreign = [row(77, prompt=9000), row(380), row(400), row(12)]
        got = sb._match_rows(foreign, ours)
        self.assertEqual([r["output_tokens"] for r in got], [400, 380])
        self.assertIsNone(sb._match_rows([row(77), row(12), row(400)], ours), "one of ours has no row")
        self.assertIsNone(sb._match_rows([row(400, prompt=9), row(380), row(5)], ours), "prompt size differs")

    def test_round(self):
        import contextlib
        import io
        n = iter(range(1, 10))
        rows = [[row(400, prefill_tok_s=p, drafts_offered=10, drafts_accepted=a, hit_rate=h)]
                for p, a, h in [(900.0, 2, 0.6), (1600.0, 6, 0.9), (1700.0, 8, 0.95)]]
        recs = [{"prompt_tokens": 8000, "output_tokens": 400, "ttft": t, "decode_tps": d, "prefill_tps": p,
                 "engine": sb._engine_summary(rows[i]), "_rows": rows[i]}
                for i, (t, d, p) in enumerate([(9.0, 30.0, 900.0),          # cold: slow, misses in VRAM
                                               (5.0, 40.0, 1600.0), (4.0, 44.0, 1700.0)])]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            t = sb._Table(sb.BENCH_COLS)
            t.open()
            rd = sb._round(t, "code", 1, 2, lambda: recs[next(n) - 1])
        self.assertEqual([r["ttft"] for r in rd["runs"]], [5.0, 4.0], "the cold run is not a hot one")
        self.assertEqual((rd["ttft"], rd["decode_tps"], rd["prompt_tokens"]), (4.5, 42.0, 8000))
        self.assertEqual((rd["engine"]["draft_accept"], rd["engine"]["vram_hit"]), (0.7, 0.925))
        self.assertEqual(rd["prefill_tps"], 1650.0)
        self.assertEqual((rd["cold"]["ttft"], rd["cold"]["engine"]["vram_hit"]), (9.0, 0.6))
        self.assertFalse(any("_rows" in r for r in rd["runs"]), "the raw rows are not saved")
        cells = [line.split("│") for line in buf.getvalue().splitlines() if line.count("│") > 2]
        runs = [c[2].strip() for c in cells if c[1].strip() == "code"]
        self.assertEqual(runs, ["cold", "hot 1", "hot 2"])

    def test_result_rows(self):
        e = sb._engine_summary([row(10, drafts_offered=10, drafts_accepted=7, hit_rate=0.5)])
        hot = {"prompt_tokens": 8012, "output_tokens": 400, "ttft": 5.0, "prefill_tps": 1600.0, "decode_tps": 40.0,
               "engine": e}
        r = {"rounds": {"code": {**hot, "cold": {**hot, "ttft": 9.0}}, "chat": {**hot, "engine": None,
                                                                               "prefill_tps": None}},
             "long": [{"want": 64000, "skipped": "context 32768"},
                      {"want": 32000, **hot, "prompt_tokens": 31234, "prefill_tps": 300.0}],
             "concurrency": [{"clients": 2, **hot, "total_tps": 48.0, "decode_tps": 25.0}]}
        cols = [c[0] for c in sb.BENCH_COLS]
        code_cold, code, chat, skip, long_, conc = sb._result_rows(r)
        self.assertEqual(dict(zip(cols, code)), {"test": "code", "run": "hot", "prompt": "8012", "answer": "400",
                                                 "1st tok": "5.00", "prefill": "1600", "decode": "40.0",
                                                 "total": "-", "drafts": "70.0%", "VRAM": "50.0%"})
        self.assertEqual((code_cold[1], code_cold[4]), ("cold", "9.00"))
        self.assertEqual(chat[5:], ["-", "40.0", "-", "-", "-"], "no engine row: nothing but the decode")
        self.assertIn("~64K prompt: skipped", skip)
        self.assertEqual((long_[0], long_[2], long_[5]), ("~32K prompt", "31.2K", "300"))
        self.assertEqual((conc[0], conc[6], conc[7]), ("2 at once", "25.0", "48.0"))

    def test_table(self):
        import contextlib
        import io
        buf = io.StringIO()
        t = sb._Table([("test", "", 6, "<"), ("decode", "tok/s", 6, ">")], indent=0)
        with contextlib.redirect_stdout(buf):
            t.open()
            t.note("model A")
            t.row(["code", "40.0"])
            t.note("model B  FAILED")
            t.close()
        lines = buf.getvalue().splitlines()
        self.assertEqual(lines, ["┌────────┬────────┐",
                                 "│ test   │ decode │",
                                 "│        │  tok/s │",
                                 "├────────┴────────┤",
                                 "│ model A         │",
                                 "├────────┬────────┤",
                                 "│ code   │   40.0 │",
                                 "├────────┴────────┤",
                                 "│ model B  FAILED │",
                                 "└─────────────────┘"])
        self.assertEqual({len(x) for x in lines}, {19})
        self.assertEqual((sb._ctx(65536), sb._ctx(1 << 20), sb._ctx(40000)), ("64K", "1M", "40000"))
        self.assertEqual((sb._tok(3990), sb._tok(31234), sb._tok(262144), sb._tok(None)), ("3990", "31.2K", "262K", "-"))


class PromptTests(unittest.TestCase):
    def test_class_prompts(self):
        for cls, lab in sb.BENCH_PROMPTS.items():
            self.assertEqual(sb._bench_prompt(cls, 0), lab, "size 0: the short lab prompt")
        for cls in list(sb.BENCH_PROMPTS) + ["log"]:
            p = sb._bench_prompt(cls, 8000)
            self.assertTrue(p.endswith(sb._TASKS[cls]), "the task comes last, after the context")
            self.assertAlmostEqual(len(p) / sb._CHARS_PER_TOKEN[cls], 8000, delta=400)
            self.assertNotEqual(p[:40], sb._bench_prompt(cls, 8000)[:40], "a new prompt each run")
            self.assertEqual(sb._bench_prompt(cls, 2000, seed=5), sb._bench_prompt(cls, 2000, seed=5))
            lines = [x for x in p.splitlines() if x.strip()]
            self.assertGreater(len(set(lines)), 0.75 * len(lines), "varied, not repeated filler")

    def test_fit(self):
        self.assertEqual(sb._fit_prompt_size(8000, 65536, 400), 8000)
        self.assertEqual(sb._fit_prompt_size(8000, None, 400), 8000)
        self.assertEqual(sb._fit_prompt_size(8000, 4096, 400), int((4096 - 600) / 1.1))
        self.assertEqual(sb._fit_prompt_size(0, 4096, 400), 0)


class TapTests(unittest.TestCase):
    """_EngineTap against a stand-in /metrics: the rows a run added, with other clients' requests alongside."""

    def setUp(self):
        self.rows, self.done = [], 0
        tc = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                keep = None if "requests=all" in self.path else 12
                doc = {"requests": tc.rows[::-1][:keep], "totals": {"requests": tc.done}}
                data = json.dumps(doc).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self._headers = sm._api_headers
        sm._api_headers = lambda: {}

    def tearDown(self):
        sm._api_headers = self._headers
        self.srv.shutdown()
        self.srv.server_close()

    def finish(self, *rs):
        self.rows += rs
        self.done += len(rs)

    def test_tap(self):
        self.finish(row(5))
        tap = sb._EngineTap(self.srv.server_address[1])
        self.assertTrue(tap.on)
        tap.mark()
        self.finish(row(400, hit_rate=0.9))
        self.assertEqual(tap.rows([res(400)])[0]["hit_rate"], 0.9)
        tap.mark()
        self.finish(row(400, hit_rate=0.5), row(17), row(380, hit_rate=0.7))   # someone else's in between
        self.assertEqual([r["hit_rate"] for r in tap.rows([res(400), res(380)])], [0.5, 0.7])
        tap.mark()
        self.finish(*[row(3)] * 20, row(400, hit_rate=0.6))                     # past the 12 rows: ?requests=all
        self.assertEqual(tap.rows([res(400)])[0]["hit_rate"], 0.6)
        self.assertEqual(tap.misses, 0)

    def test_no_row(self):
        tap = sb._EngineTap(self.srv.server_address[1])
        tap.WAIT_S = 0.3
        tap.mark()
        self.assertIsNone(tap.rows([res(400)]), "the row never came")
        self.assertEqual(tap.misses, 1)

    def test_no_metrics(self):
        self.assertFalse(sb._EngineTap(1).on)       # nothing listens: the benchmark goes on without engine figures


if __name__ == "__main__":
    unittest.main(verbosity=2)
