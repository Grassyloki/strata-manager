"""Tests for the registry and the router.

    python -m pytest tests/ -q          (or: python tests/test_logic.py)

The router tests start the real strata_router.py on free ports with a
temporary registry whose models run tests/fake_frontend.py: no GPU, no engine.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
# One sandbox a process: run as `tests.test_logic`, this module is imported a second time (as `test_logic`, by
# test_engines), and a second folder would point the router subprocess away from the registry the tests wrote.
_TMP = os.environ.get("STRATA_MGR_TEST_SANDBOX") or tempfile.mkdtemp(prefix="strata-mgr-test-")
os.environ["STRATA_MGR_TEST_SANDBOX"] = _TMP
os.environ["STRATA_MGR_DIR"] = _TMP
os.environ["STRATA_MGR_LOG_DIR"] = os.path.join(_TMP, "logs")
os.environ["STRATA_MGR_USER"] = "root" if os.geteuid() == 0 else os.environ.get("USER", "")
import strata_registry as sr  # noqa: E402


def free_ports(n: int) -> list[int]:
    """n distinct free ports: every socket stays bound until all are chosen (one at a time, the kernel can
    hand the same port out twice, and a fake frontend that cannot bind exits: a 503 in the first test)."""
    socks = []
    try:
        for _ in range(n):
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            socks.append(s)
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


def free_port() -> int:
    return free_ports(1)[0]


class RegistryTests(unittest.TestCase):
    def test_set_arg(self):
        a = ["--pack", "/p", "--experts", "5", "--vision", "on", "--lazy"]
        self.assertEqual(sr.set_arg(a, "--experts", "6")[3], "6")
        self.assertNotIn("--vision", sr.set_arg(a, "--vision", None))
        self.assertEqual(sr.set_arg(a, "--vision", None), ["--pack", "/p", "--experts", "5", "--lazy"])
        self.assertEqual(sr.set_arg(a, "--new", True)[-1], "--new")
        self.assertEqual(sr.set_arg(a, "--lazy", None), a[:-1])
        self.assertEqual(sr.get_arg(a, "--experts"), "5")
        self.assertIs(sr.get_arg(a, "--lazy"), True)

    def test_find_model(self):
        reg = sr.default_registry()
        self.assertEqual(sr.find_model(reg, "deepseek-v4.1-flash"), "deepseek")
        self.assertEqual(sr.find_model(reg, "GLM-5.3-Flash"), "glm")
        self.assertEqual(sr.find_model(reg, "strata/qwen3.8-flash-next:latest"), "flashnext")
        self.assertIsNone(sr.find_model(reg, "claude-sonnet"))

    def test_default_registry_validates(self):
        sr.validate(sr.default_registry())

    def test_max_body_validated(self):
        reg = sr.default_registry()
        for bad in (0, -1, "256", True, 1e9):
            reg["router"]["max_body_mib"] = bad
            with self.assertRaises(sr.RegistryError):
                sr.validate(reg)

    def test_write_does_not_follow_a_planted_symlink(self):
        victim = os.path.join(_TMP, "victim")
        with open(victim, "w") as f:
            f.write("keep")
        target = os.path.join(_TMP, "planted.json")
        for n in range(1, 4096):        # every temp name the old code could have picked
            try:
                os.symlink(victim, f"{target}.tmp.{n}")
            except FileExistsError:
                pass
        sr.write_json(target, {"a": 1})
        sr._write_private(target, "x")
        with open(victim) as f:
            self.assertEqual(f.read(), "keep")
        self.assertEqual(os.stat(target).st_mode & 0o777, 0o600)

    def test_port_clash(self):
        reg = sr.default_registry()
        reg["models"]["glm"]["backend_port"] = reg["models"]["deepseek"]["port"]
        with self.assertRaises(sr.RegistryError):
            sr.validate(reg)

    def test_profile_chain_and_run_config(self):
        cfgp = os.path.join(_TMP, "base.json")
        with open(cfgp, "w") as f:
            json.dump({"exe": "/bin/true", "args": ["--experts", "5", "--x", "1"], "env": {"A": "1"},
                       "port": 1, "host": "h", "log": "/old.log"}, f)
        m = {"engine": "e", "port": 1, "backend_port": 2, "default_profile": "a", "gpus": [0, 1],
             "profiles": {"a": {"config": cfgp, "desc": "base"},
                          "b": {"extends": "a", "set_args": {"--experts": "6"}, "env": {"B": "2"}},
                          "c": {"extends": "b", "set_args": {"--x": None}, "env": {"A": None}, "desc": "c"}}}
        cfg = sr.build_run_config("k", m, "c")
        self.assertEqual(cfg["args"], ["--experts", "6"])
        self.assertEqual(cfg["env"], {"B": "2"})
        self.assertNotIn("port", cfg)
        self.assertEqual(cfg["log"], sr.engine_log_path("k"))
        self.assertEqual(cfg["gpu"], [0, 1])
        self.assertIn("localhost", cfg["allowed_hosts"])
        self.assertNotIn("api_key", cfg)
        m2 = dict(m, model_id="qwen-128k", aliases=["q128"])
        self.assertEqual(sr.build_run_config("k", m2, "c")["aliases"], ["qwen-128k", "k", "q128"])
        self.assertEqual(sr.build_run_config("k", m, "c", api_key="sk-b")["api_key"], "sk-b")
        self.assertEqual(sr.effective_profile(m, "b")["desc"], "base")
        m["profiles"]["a"]["extends"] = "c"
        with self.assertRaises(sr.RegistryError):
            sr.profile_chain(m, "b")

    def test_engine_default_args(self):
        cfgp = os.path.join(_TMP, "base-da.json")
        with open(cfgp, "w") as f:
            json.dump({"exe": "/bin/true", "args": ["--y", "1"]}, f)
        cfgk = os.path.join(_TMP, "base-da-kv.json")
        with open(cfgk, "w") as f:
            json.dump({"exe": "/bin/true", "args": ["--kv-resident", "65536"]}, f)
        reg = {"router": {}, "engines": {"s": {"python": "p", "server": "s", "engine_arg": "e",
                                               "default_args": {"--kv-resident": "32768"}}},
               "models": {"s": {"engine": "s", "port": 2100, "backend_port": 2101, "default_profile": "a",
                                "profiles": {"a": {"config": cfgp},
                                             "new": {"extends": "a", "set_args": {"--z": "2"}},
                                             "off": {"extends": "a", "set_args": {"--kv-resident": None}},
                                             "big": {"extends": "a", "set_args": {"--kv-resident": "49152"}},
                                             "own": {"config": cfgk}}}}}
        sr.validate(reg)
        m = reg["models"]["s"]
        args = lambda p: sr.build_run_config("s", m, p, reg=reg)["args"]
        self.assertEqual(sr.get_arg(args("a"), "--kv-resident"), "32768", "engine default added")
        self.assertEqual(sr.get_arg(args("new"), "--kv-resident"), "32768", "new profiles inherit it")
        self.assertIsNone(sr.get_arg(args("off"), "--kv-resident"), "a profile can remove it")
        self.assertEqual(sr.get_arg(args("big"), "--kv-resident"), "49152", "a profile's value wins")
        self.assertEqual(args("own"), ["--kv-resident", "65536"], "a base config's own value wins")
        self.assertIsNone(sr.get_arg(sr.build_run_config("s", m, "a")["args"], "--kv-resident"),
                          "no registry: untouched")
        reg["engines"]["s"]["default_args"] = ["--kv-resident"]
        with self.assertRaises(sr.RegistryError):
            sr.validate(reg)

    def test_parallel(self):
        cfgp = os.path.join(_TMP, "base-par.json")
        with open(cfgp, "w") as f:
            json.dump({"exe": "/bin/true", "args": ["--y", "1"]}, f)
        reg = {"router": {}, "engines": {"s": {"python": "p", "server": "s", "engine_arg": "e"},
                                         "m": {"python": "p", "server": "s", "engine_arg": "e", "api": "maya",
                                               "parallel_arg": "--parallel"}},
               "models": {k: {"engine": e, "port": pt, "backend_port": pt + 1, "default_profile": "a",
                              "profiles": {"a": {"config": cfgp}, "b": {"extends": "a", "parallel": 5},
                                           "one": {"extends": "a", "parallel": 1}}}
                          for k, e, pt in (("s", "s", 2000), ("m", "m", 2010))}}
        sr.validate(reg)
        self.assertEqual(sr.parallel_for(reg, "s", "a"), 4, "the default is 4")
        self.assertEqual(sr.parallel_source(reg, "s", "a"), "default")
        self.assertEqual(sr.build_run_config("s", reg["models"]["s"], "a", reg=reg)["parallel"], 4)
        self.assertEqual(sr.build_run_config("m", reg["models"]["m"], "a", reg=reg)["args"],
                         ["--y", "1", "--parallel", "4"])
        self.assertNotIn("parallel", sr.build_run_config("m", reg["models"]["m"], "a", reg=reg))
        self.assertEqual(sr.parallel_for(reg, "s", "b"), 5)
        self.assertEqual(sr.parallel_source(reg, "s", "b"), "profile")
        one = sr.build_run_config("s", reg["models"]["s"], "one", reg=reg)
        self.assertNotIn("parallel", one, "1 = the engine's own one-at-a-time")
        self.assertEqual(sr.build_run_config("m", reg["models"]["m"], "one", reg=reg)["args"], ["--y", "1"])
        reg["models"]["s"]["parallel"] = 3
        self.assertEqual((sr.parallel_for(reg, "s", "a"), sr.parallel_source(reg, "s", "a")), (3, "model"))
        self.assertEqual(sr.parallel_for(reg, "s", "b"), 5, "a profile's wins over the model's")
        reg["router"]["parallel"] = 1
        self.assertEqual(sr.parallel_for(reg, "m", "a"), 1)
        self.assertNotIn("parallel", sr.build_run_config("s", reg["models"]["s"], "a"), "no registry: untouched")
        for bad in (0, 9, "2", True):
            reg["models"]["s"]["parallel"] = bad
            with self.assertRaises(sr.RegistryError):
                sr.validate(reg)


    def test_profile_names_ports_and_quant(self):
        reg = sr.default_registry()
        m = reg["models"]["deepseek"]
        m["profiles"]["big"] = {"extends": m["default_profile"], "names": ["deepseek-1m", "ds-1m"], "port": 10199,
                                "set_args": {"--max-context": "1048576"}}
        sr.validate(reg)
        self.assertEqual(sr.find_target(reg, "DS-1M"), ("deepseek", "big"))
        self.assertEqual(sr.find_target(reg, "deepseek-v4.1-flash"), ("deepseek", None))
        self.assertEqual(sr.find_model(reg, "deepseek-1m"), "deepseek")
        self.assertEqual(sr.request_name("deepseek", m, "big"), "deepseek-1m")
        self.assertEqual(sr.request_name("deepseek", m, m["default_profile"]), "deepseek-v4.1-flash")
        for bad in ({"names": ["glm-5.3-flash"]},                       # another model's name
                    {"port": reg["models"]["glm"]["port"]},             # another model's port
                    {"names": "deepseek-1m"}, {"quant": 8}):
            r2 = json.loads(json.dumps(reg))
            r2["models"]["glm"]["profiles"]["x"] = {"extends": r2["models"]["glm"]["default_profile"], **bad}
            with self.assertRaises(sr.RegistryError, msg=str(bad)):
                sr.validate(r2)
        r2 = json.loads(json.dumps(reg))
        r2["models"]["glm"]["profiles"]["x"] = {"extends": r2["models"]["glm"]["default_profile"], "names": ["ds-1m"]}
        with self.assertRaises(sr.RegistryError):
            sr.validate(r2)

    def test_quant(self):
        self.assertEqual([sr.quant_of(p) for p in ("/p/dsv41-ud-q8_k_xl", "/m/X-UD-Q4_K_XL-00001-of-00004.gguf",
                                                   "/p/atomic-1214-iq3xxs", "/m/Q4_K_M/x-Q4_K_M.gguf", "/m/a-BF16.gguf",
                                                   "/p/Maya-M/pack", "/m/qwen3.8-flash")],
                         ["UD-Q8_K_XL", "UD-Q4_K_XL", "IQ3_XXS", "Q4_K_M", "BF16", "", ""])
        a, b = (os.path.join(_TMP, f"q-{n}.json") for n in "ab")
        with open(a, "w") as f:
            json.dump({"args": ["--pack", "/p/x-ud-q8_k_xl", "--draft-model", "/d/small-q4_0.pack"]}, f)
        with open(b, "w") as f:
            json.dump({"args": ["--glm-pack", "/p/Maya-L/pack"]}, f)
        reg = {"router": {}, "engines": {"e": {"python": "p", "server": "s", "engine_arg": "x"}},
               "models": {"k": {"engine": "e", "port": 2200, "backend_port": 2201, "default_profile": "a",
                                "profiles": {"a": {"config": a},
                                             "a1m": {"extends": "a", "set_args": {"--max-context": "1048576"}},
                                             "b": {"config": b, "quant": "Maya-L"},
                                             "b2": {"extends": "b", "config": a}}}}}
        sr.validate(reg)
        self.assertEqual([sr.profile_quant(reg, "k", p) for p in ("a", "a1m", "b", "b2")],
                         ["UD-Q8_K_XL", "UD-Q8_K_XL", "Maya-L", "UD-Q8_K_XL"],
                         "the model file, not the drafter; another base config drops an inherited quant")
        self.assertEqual(sr.profile_context(reg, "k", "a1m"), 1048576)

    def test_weights(self):
        self.assertEqual([sr.weights_of(p) for p in ("/m/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
                                                     "/m/Swift-1.5-Qwen3.8-Flash-Next-Q4_K_M.gguf", "/p/pack")],
                         ["Qwen3.8-Flash-Next", "Swift-1.5-Qwen3.8-Flash-Next", ""])
        a, b = (os.path.join(_TMP, f"w-{n}.json") for n in "ab")
        with open(a, "w") as f:
            json.dump({"model_name": "catalog-name", "args": ["--pack", "/p/x", "--native", "/m/Real-Model-Q8_0.gguf"]}, f)
        with open(b, "w") as f:
            json.dump({"model_name": "catalog-name", "args": ["--pack", "/p/dsv41-1214-ud-q8_k_xl"]}, f)
        reg = {"router": {}, "engines": {"e": {"python": "p", "server": "s", "engine_arg": "x"}},
               "models": {"k": {"engine": "e", "port": 2300, "backend_port": 2301, "default_profile": "a",
                                "profiles": {"a": {"config": a}, "b": {"config": b},
                                             "c": {"config": b, "weights": "deepseek-v4.1f-1214"},
                                             "c1m": {"extends": "c", "set_args": {"--max-context": "1048576"}},
                                             "d": {"extends": "c", "config": a}}}}}
        sr.validate(reg)
        self.assertEqual([sr.profile_weights(reg, "k", p) for p in ("a", "b", "c", "c1m", "d")],
                         ["Real-Model", "catalog-name", "deepseek-v4.1f-1214", "deepseek-v4.1f-1214", "Real-Model"],
                         "the GGUF's name, else model_name; inherited unless the profile has its own config")

    def test_history(self):
        path = os.path.join(_TMP, "hist", "models.json")
        reg = sr.default_registry()
        sr.save_registry(reg, path)
        self.assertEqual(sr.history(path), [], "nothing replaced yet")
        reg["router"]["parallel"] = 3
        sr.save_registry(reg, path)
        sr.save_registry(reg, path)
        self.assertEqual(len(sr.history(path)), 1, "an unchanged save keeps no copy")
        reg["router"]["parallel"] = 2
        sr.save_registry(reg, path)
        kept = sr.history(path)
        self.assertEqual([sr.read_json(p)["router"]["parallel"] for p in kept], [3, 4], "newest first")
        old, sr.HISTORY_KEEP = sr.HISTORY_KEEP, 2
        try:
            for n in (5, 6, 7):
                reg["router"]["parallel"] = n
                sr.save_registry(reg, path)
        finally:
            sr.HISTORY_KEEP = old
        self.assertEqual([sr.read_json(p)["router"]["parallel"] for p in sr.history(path)], [6, 5])


class CliTests(unittest.TestCase):
    """The TUI runs every action through the command line's parser: each argv it builds must parse."""

    def test_tui_argv_parse(self):
        import strata_manager as sm
        p = sm._parser()
        for argv in (["load", "m"], ["unload"], ["stop", "m"], ["start", "m", "--profile", "p"],
                     ["restart", "m", "--profile", "p"], ["parallel", "--default", "3"], ["parallel", "m", "2", "--now"],
                     ["keepalive", "m", "--off"], ["hold", "--off"], ["hold", "--for", "2h", "--reason=-lab, 2h"],
                     ["test", "m"], ["benchmark", "m", "--profile=p", "--prompt-tokens", "32000",
                                     "--concurrency", "1", "--concurrency", "2"],
                     ["settings", "m", "--profile", "p"], ["profiles", "m"], ["profiles", "m", "--default", "p"],
                     ["profiles", "m", "--edit"], ["groups", "save", "1", "--name=-x"], ["groups", "restore", "1"],
                     ["autostart", "set", "1"], ["groups", "clear", "1"], ["router", "install"],
                     ["apikey", "new", "--", "-odd name"], ["apikey", "rename", "--", "a", "b"], ["tokens", "--poll"],
                     ["doctor"], ["history"], ["history", "restore", "2"], ["engines", "prune"],
                     ["engines", "remove", "a", "b"]):
            a = p.parse_args(argv)
            self.assertTrue(callable(a.fn), argv)
        a = p.parse_args(["benchmark", "m"])
        self.assertEqual((a.cold, a.prompt_size, a.concurrency), (1, 8000, []), "defaults come from the parser")
        self.assertEqual(p.parse_args(["apikey", "new", "--", "-odd name"]).name, "-odd name")


def parse_lp(text: str) -> list[tuple[str, dict, dict, int | None]]:
    """InfluxDB line protocol back into (measurement, tags, fields, timestamp), for the tests."""
    out = []
    for line in text.splitlines():
        parts, cur, quoted, i = [], "", False, 0
        while i < len(line):
            c = line[i]
            if c == "\\" and i + 1 < len(line):
                cur += line[i:i + 2]
                i += 2
                continue
            if c == '"':
                quoted = not quoted
            if c == " " and not quoted:
                parts.append(cur)
                cur = ""
            else:
                cur += c
            i += 1
        parts.append(cur)

        def split(s, sep):
            res, cur, quoted, i = [], "", False, 0
            while i < len(s):
                if s[i] == "\\" and i + 1 < len(s):
                    cur += s[i + 1]
                    i += 2
                    continue
                if s[i] == '"':
                    quoted = not quoted
                if s[i] == sep and not quoted:
                    res.append(cur)
                    cur = ""
                else:
                    cur += s[i]
                i += 1
            return res + [cur]
        head = split(parts[0], ",")
        tags = dict(t.split("=", 1) for t in head[1:])
        fields = {}
        for f in split(parts[1], ","):
            k, v = f.split("=", 1)
            if v.startswith('"'):
                fields[k] = v[1:-1]
            elif v.endswith("i"):
                fields[k] = int(v[:-1])
            elif v in ("true", "false"):
                fields[k] = v == "true"
            else:
                fields[k] = float(v)
        out.append((head[0], tags, fields, int(parts[2]) if len(parts) > 2 else None))
    return out


class MetricsTests(unittest.TestCase):
    def sniff(self, ctype, data: bytes, step: int = 5, encoding=None):
        import strata_router as rt
        s = rt.UsageSniffer(ctype, encoding)
        for i in range(0, len(data), step):
            s.feed(data[i:i + step])
        return s.finish()

    def test_openai_json_and_stream(self):
        body = json.dumps({"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 8,
                                                    "prompt_tokens_details": {"cached_tokens": 100}}},
                          indent=2).encode()                       # pretty-printed: not line by line
        self.assertEqual(self.sniff("application/json", body), {"in": 120, "out": 8, "cached": 100})
        sse = (b'data: {"choices":[{"delta":{"content":"the \\"usage\\" word"}}]}\n\n'
               b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3},'
               b'"timings":{"predicted_per_second":41.5,"prompt_per_second":0,"prompt_ms":12.5}}\n\n'
               b"data: [DONE]\n\n")
        self.assertEqual(self.sniff("text/event-stream; charset=utf-8", sse, 3),
                         {"in": 10, "out": 3, "decode_tok_s": 41.5, "prompt_ms": 12.5})

    def test_anthropic_responses_ollama(self):
        sse = (b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":500,'
               b'"output_tokens":0}}}\n\nevent: message_delta\ndata: {"type":"message_delta","usage":'
               b'{"input_tokens":1,"cache_creation_input_tokens":99,"cache_read_input_tokens":400,'
               b'"output_tokens":12}}\n\n')
        self.assertEqual(self.sniff("text/event-stream", sse), {"in": 500, "out": 12, "cached": 400})
        resp = (b'event: response.completed\ndata: {"type":"response.completed","response":{"usage":'
                b'{"input_tokens":30,"input_tokens_details":{"cached_tokens":20},"output_tokens":4}}}\n\n')
        self.assertEqual(self.sniff("text/event-stream", resp), {"in": 30, "out": 4, "cached": 20})
        nd = b'{"done":false}\n{"done":true,"prompt_eval_count":9,"eval_count":20,"eval_duration":500000000}'
        self.assertEqual(self.sniff("application/x-ndjson", nd), {"in": 9, "out": 20, "decode_tok_s": 40.0})

    def test_unreadable_answers_count_nothing(self):
        import strata_router as rt
        self.assertEqual(self.sniff("application/json", b'{"usage":{"prompt_tokens":1}}', encoding="gzip"), {})
        self.assertEqual(self.sniff("text/html", b'{"usage":{"prompt_tokens":1}}'), {})
        big = b'data: {"usage":{"prompt_tokens":7},"pad":"' + b"x" * (rt.UsageSniffer.MAX + 10) + b'"}\n'
        ok = b'data: {"usage":{"prompt_tokens":3,"completion_tokens":1}}\n'
        self.assertEqual(self.sniff("text/event-stream", big + ok, 1 << 20), {"in": 3, "out": 1},
                         "an over-long line is skipped, the next one read")

    def test_line_protocol(self):
        import strata_router as rt
        line = rt.lp_line("m x", {"client": "bob smith", "empty": "", "model": "a=b,c", "none": None},
                          {"s": 'say "hi"\\', "i": 3, "f": 1.0, "b": True, "n": None, "nan": float("nan")}, 7)
        self.assertEqual(line, 'm\\ x,client=bob\\ smith,model=a\\=b\\,c s="say \\"hi\\"\\\\",i=3i,f=1.0,b=true 7')
        self.assertEqual(parse_lp(line), [("m x", {"client": "bob smith", "model": "a=b,c"},
                                           {"s": 'say "hi"\\', "i": 3, "f": 1.0, "b": True}, 7)])
        self.assertIsNone(rt.lp_line("m", {"t": "x"}, {"n": None}))
        self.assertEqual([rt.gen_endpoint(p) for p in ("/v1/chat/completions", "/v1/completions", "/v1/messages",
                                                       "/v1/messages/count_tokens", "/v1/responses", "/api/chat",
                                                       "/load")],
                         ["chat", "completions", "messages", None, "responses", "ollama_chat", None])


class ExpertLogTests(unittest.TestCase):
    """Lines as the engines wrote them (Strata 0.1.81, strata-dsv41, Maya v1.2.19 and v1.1.81)."""
    STRATA = ("[strata] 2026-12-18 23:00:53 engine started: /x/strata --serve --pack /x/packs/y\n"
              "strata generate: expert cache 6309 slots, 18.41 GiB of VRAM; policy is\n")
    PEER = ("strata generate: peer GPU 1: 9966 experts, 29.13 GiB (filled in 4.9 s); with the primary's 6309 "
            "that is 16275 of 24576 on the GPUs\n")
    SLOTS = ("strata serve: #4870 mid-coverage expert cache (6309 of 24576 slots, 25.7%): adaptive defaults every "
             "4 -> 2, swaps 96 -> 192, decay 0.70 -> 0.92\n")
    HITS = ("strata serve: decode expert cache hit rate: 96.7% (1838860 hits / 1901283 lookups); 2001117 more read "
            "by the GPU over PCIe or from another GPU (51.3% of all 3902400 routed)\n")
    MAYA_START = "[maya] starting the engine: reading the model's weights ...\n"
    DS4 = ("ds4: prompt chunk 8192 (about 85% of the experts on the CPU lane)\n"
           "ds4: CUDA0 layers [0, 40] (tensor parallel 2, part 0) + head + blocks 0: weights 9.16 GB, experts "
           "18.75 GB (1860 of 15488 in VRAM), caches 0.50 GB, 437 MiB free\n"
           "ds4: CUDA1 layers [0, 42] (tensor parallel 2, part 1) + blocks 1,2: weights 9.21 GB, experts 18.90 GB "
           "(1867 of 15616 in VRAM), caches 0.50 GB, 915 MiB free\n")
    DONE = "[maya] done: 979 tokens in 153 s (34.4 tok/s) (stop, cancel=False), expert cache 63.8% hit\n"
    GLM = ("glm split auto: layers [0, 24) on CUDA0, [24, 45) on CUDA1 - a token 8.8 ms predicted (CUDA0 8.1 ms, 153 "
           "slots a layer | CUDA1 8.8 ms, 144 slots a layer), 88% of the routed experts in VRAM\n"
           "glm fast: CUDA0 layers [0,24) expert pool 25.42 GB, 122-186 slots/layer (3138 total)\n"
           "glm fast: CUDA1 layers [24,45) expert pool 25.58 GB, 113-160 slots/layer, the draft layer 141 (3109 total)\n"
           "glm fast: CUDA0 tiers warm: 6048 experts (52.4 GB) in 18 s (2934.9 MB/s; slot order, parallel reads)\n")
    GLM_LAST = "glm fast: CUDA1 tiers warm: 6336 experts (55.8 GB) in 11 s (5295.8 MB/s; slot order, parallel reads)\n"

    def setUp(self):
        import strata_router as rt
        self.path = os.path.join(tempfile.mkdtemp(dir=_TMP), "m-engine.log")
        self.write(self.STRATA + self.SLOTS + self.HITS)        # an earlier frontend's
        self.log = rt.ExpertLog(self.path)

    def write(self, text, mode="a"):
        with open(self.path, mode) as f:
            f.write(text)

    def held(self):
        f = self.log.fields()
        return f.get("experts_resident"), f.get("experts_total"), f.get("experts_vram_pct"), f.get("expert_hit_pct")

    def test_strata(self):
        self.assertEqual(self.log.fields(), {}, "only what was logged since the frontend started")
        self.write(self.STRATA + self.SLOTS)
        self.assertEqual(self.held(), (6309, 24576, 25.67, None), "one GPU")
        self.write(self.STRATA + self.PEER + self.SLOTS + self.HITS)
        self.assertEqual(self.log.fields(), {"experts_resident": 16275, "experts_total": 24576,
                                             "experts_vram_pct": 66.22, "expert_hit_pct": 96.7,
                                             "expert_hits": 1838860, "expert_lookups": 1901283}, "both GPUs")
        self.write(self.STRATA)
        self.assertEqual(self.log.fields(), {}, "a new engine: nothing known yet")

    def test_maya_deepseek(self):
        self.write(self.MAYA_START + self.DS4)
        self.assertEqual(self.held(), (1864, 15552, 11.99, None), "whole experts, not the halves of tensor parallel")
        self.write("[maya] answering: 5 of max 9 tokens, 1.0 tok/s, 1 s" + self.DONE)
        self.assertEqual(self.held(), (1864, 15552, 11.99, 63.8))
        self.write(self.MAYA_START + self.DS4.replace("(tensor parallel 2, part 0) ", "")
                   .replace("(tensor parallel 2, part 1) ", ""))
        self.assertEqual(self.held()[:2], (3727, 31104), "split by layers: each GPU has its own experts")

    def test_maya_glm(self):
        self.write(self.MAYA_START + self.GLM)
        self.assertEqual(self.log.fields(), {}, "not before every GPU has told both numbers")
        self.write(self.GLM_LAST + self.DONE)
        self.assertEqual(self.held(), (6247, 12384, 50.44, 63.8))

    def test_partial_line_and_truncated_log(self):
        self.write(self.STRATA + self.SLOTS + self.HITS[:60])
        self.assertEqual(self.held(), (6309, 24576, 25.67, None))
        self.write(self.HITS[60:])
        self.assertEqual(self.held()[3], 96.7)
        self.write(self.STRATA + self.PEER, "w")
        self.assertEqual(self.held(), (16275, 24576, 66.22, None))
        os.unlink(self.path)
        self.assertEqual(self.held(), (16275, 24576, 66.22, None), "no log: what it knew")


class TokenBookTests(unittest.TestCase):
    def test_identity(self):
        import strata_router as rt
        book = rt.TokenBook()
        book.doc = {"models": {}, "hours": {}, "days": {}}
        book.sample("m", 1, {"since": 1, "prompt_tokens": 100, "output_tokens": 10})
        book.sample("m", 1, {"since": 1, "prompt_tokens": 150, "output_tokens": 30})
        self.assertEqual((book.doc["models"]["m"]["in"], book.doc["models"]["m"]["out"]), (150, 30))
        book.sample("m", 2, {"since": 2, "prompt_tokens": 5, "output_tokens": 1})    # a new process
        self.assertEqual((book.doc["models"]["m"]["in"], book.doc["models"]["m"]["out"]), (155, 31))
        self.assertEqual(book.summary()["windows"]["24h"], [155, 31])


class RouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(sr.CONFIG_DIR, exist_ok=True)
        cls.ports = dict(zip(("router", "a", "b", "a_be", "b_be", "a_big"), free_ports(6)))
        for k, api in (("a", "strata"), ("b", "maya")):
            with open(os.path.join(sr.CONFIG_DIR, f"{k}.json"), "w") as f:
                json.dump({"exe": "/bin/true", "args": ["--max-context", "4096"] if k == "a" else [],
                           "model_name": f"model-{k}", "api": api}, f)
        with open(os.path.join(sr.CONFIG_DIR, "a-big.json"), "w") as f:     # a's "big" profile, its own name
            json.dump({"exe": "/bin/true", "args": ["--max-context", "8192"], "model_name": "model-a-big"}, f)
        reg = {"router": {"port": cls.ports["router"], "host": "127.0.0.1", "swap_grace_s": 1, "idle_unload_s": 4,
                          "queue_timeout_s": 30, "default_model": "a", "max_body_mib": 1},
               "engines": {e: {"python": sys.executable, "server": [os.path.join(HERE, "fake_frontend.py")],
                               "engine_arg": "fake", "api": e, "cwd": HERE,
                               **({"parallel_arg": "--parallel"} if e == "maya" else {})}
                           for e in ("strata", "maya")},
               "models": {k: {"name": f"Model {k.upper()}", "model_id": f"model-{k}", "engine": api,
                              "port": cls.ports[k], "backend_port": cls.ports[f"{k}_be"], "gpus": [],
                              "default_profile": "p",
                              "profiles": {"p": {"config": f"configs/{k}.json"},
                                           "q": {"extends": "p", "set_args": {"--x": "1"}}}}
                          for k, api in (("a", "strata"), ("b", "maya"))}}
        reg["models"]["a"]["profiles"]["big"] = {"config": "configs/a-big.json", "names": ["model-a-big"],
                                                 "port": cls.ports["a_big"], "quant": "Q8_0"}
        sr.save_registry(reg)
        cls.router_out = open(os.path.join(_TMP, "router-test.out"), "w")
        cls.proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "strata_router.py")],
                                    stdout=cls.router_out, stderr=subprocess.STDOUT)
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                cls.status()
                break
            except OSError:
                time.sleep(0.2)
        with open(sr.CONTROL_TOKEN_FILE) as f:
            cls.token = f.read().strip()
        cls.key = sr.load_api_keys()[0]["key"]

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait(30)
        cls.router_out.close()
        if os.environ.get("STRATA_TEST_SHOW_ROUTER_LOG") or os.environ.get("CI"):
            for path in (cls.router_out.name, os.path.join(sr.LOG_DIR, "router.log")):
                if os.path.exists(path):
                    with open(path, errors="replace") as f:
                        sys.stderr.write(f"\n--- {path} (last 60 lines) ---\n" + "".join(f.readlines()[-60:]))

    @classmethod
    def status(cls):
        with urllib.request.urlopen(f"http://127.0.0.1:{cls.ports['router']}/router/status", timeout=5) as r:
            return json.loads(r.read())

    def post(self, port, path, body, headers=None, timeout=30, key=True):
        auth = {"Authorization": f"Bearer {self.key}"} if key else {}
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **auth, **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def ctl(self, op, **kw):
        return self.post(self.ports["router"], f"/router/{op}", kw, {"X-Strata-Control": self.token}, key=False)

    def chat(self, port, model="x", content="hi"):
        return self.post(port, "/v1/chat/completions",
                         {"model": model, "messages": [{"role": "user", "content": content}]})

    def test_1_routing_and_swap(self):
        s, d = self.chat(self.ports["a"])
        self.assertEqual((s, d["model"]), (200, "model-a"))
        self.assertEqual(self.status()["router"]["owner"], "a")
        s, d = self.chat(self.ports["router"], "model-b")
        self.assertEqual((s, d["model"]), (200, "model-b"))
        self.assertEqual(self.status()["router"]["owner"], "b")
        s, d = self.chat(self.ports["router"], "nope")
        self.assertEqual(s, 404)
        s, d = self.chat(self.ports["router"], "")         # no model: the loaded one
        self.assertEqual(d["model"], "model-b")

    def test_2_waits_for_running_request(self):
        self.chat(self.ports["a"])
        out = {}
        t = threading.Thread(target=lambda: out.update(r=self.chat(self.ports["a"], content="slow")))
        t.start()
        time.sleep(0.5)
        t0 = time.time()
        s, d = self.chat(self.ports["b"])
        t.join()
        self.assertEqual(out["r"][0], 200, "the running request on A finished")
        self.assertEqual(s, 200)
        self.assertGreater(time.time() - t0, 1.0, "B waited for A's turn")

    def test_3_pin_and_hold(self):
        self.ctl("pin", model="a", on=True)
        time.sleep(1.5)
        s, d = self.chat(self.ports["b"])
        self.assertEqual(s, 503)
        self.assertIn("pinned", d["error"]["message"])
        self.ctl("pin", model="a", on=False)
        s, _ = self.ctl("hold", on=True, seconds=60, reason="unit test")
        self.assertEqual(s, 200)
        s, d = self.chat(self.ports["a"])
        self.assertEqual(s, 503)
        self.ctl("hold", on=False)
        self.assertEqual(self.chat(self.ports["a"])[0], 200)

    def test_4_control_needs_token(self):
        s, _ = self.post(self.ports["router"], "/router/unload", {}, key=False)
        self.assertEqual(s, 403)

    def test_5_idle_unload(self):
        self.chat(self.ports["a"])
        deadline = time.time() + 20
        while time.time() < deadline and self.status()["router"]["owner"]:
            time.sleep(0.5)
        self.assertIsNone(self.status()["router"]["owner"])

    def test_6_profile_restart_and_disable(self):
        s, d = self.ctl("restart", model="a", profile="q")
        self.assertEqual((s, d["profile"]), (200, "q"))
        self.assertEqual(self.chat(self.ports["a"])[0], 200)
        self.ctl("disable", model="b")
        with self.assertRaises(OSError):
            self.chat(self.ports["b"])
        self.ctl("enable", model="b")
        time.sleep(0.5)
        self.assertEqual(self.chat(self.ports["b"])[0], 200)

    def test_7_host_header_passes_through(self):
        req = urllib.request.Request(f"http://127.0.0.1:{self.ports['a']}/whoami", headers={"Host": "aibox:1234"})
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.loads(r.read())
        self.assertEqual(d["host"], "aibox:1234")
        self.assertEqual(d["xff"], "127.0.0.1")

    def test_8_stream_and_tokens(self):
        req = urllib.request.Request(f"http://127.0.0.1:{self.ports['a']}/v1/chat/completions",
                                     data=json.dumps({"model": "x", "stream": True, "messages": []}).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=20) as r:
            lines = [ln for ln in r if ln.startswith(b"data:")]
        self.assertEqual(len(lines), 7, "5 chunks, the usage chunk, [DONE]")
        self.ctl("poll")
        self.assertGreater(self.status()["tokens"]["all"][1], 0)

    def test_9_api_key(self):
        for port in (self.ports["router"], self.ports["a"], self.ports["b"]):
            s, d = self.post(port, "/v1/chat/completions", {"model": "model-a", "messages": []}, key=False)
            self.assertEqual((s, d["error"]["type"]), (401, "authentication_error"))
            s, _ = self.post(port, "/v1/chat/completions", {"model": "model-a", "messages": []}, key=False,
                             headers={"Authorization": "Bearer wrong"})
            self.assertEqual(s, 401)
        s, d = self.post(self.ports["router"], "/v1/chat/completions", {"model": "model-a", "messages": []}, key=False,
                         headers={"x-api-key": self.key, "Host": "aibox.example.lan:10100"})
        self.assertEqual(s, 200, "x-api-key, any host name")

        def get(path, port=None, **h):
            req = urllib.request.Request(f"http://127.0.0.1:{port or self.ports['router']}{path}", headers=h)
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                return e.code
        self.assertEqual(get("/v1/models"), 401)
        self.assertEqual(get("/v1/models", Authorization=f"Bearer {self.key}"), 200)
        self.assertEqual(get("/health"), 200)
        self.assertEqual(get("/"), 200, "the status page")
        self.assertEqual(get("/router/status"), 200, "loopback: the manager reads it without a key")
        self.assertEqual(get("/metrics", self.ports["a"]), 401)

    def test_10_keys_live_and_swapped(self):
        # The frontend sees the backend key, never the client's. (This test runs first, while the router is
        # still starting the frontends: the router waits for one that is not listening yet.)
        req = urllib.request.Request(f"http://127.0.0.1:{self.ports['a']}/whoami",
                                     headers={"x-api-key": self.key})
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.loads(r.read())
        self.assertEqual(d["auth"], f"Bearer {sr.backend_key(create=False)}")
        self.assertIsNone(d["xkey"])
        # A new key works on the next request, a revoked one stops working: no restart.
        keys = sr.load_api_keys()
        new = {"name": "unit", "key": sr.new_api_key(), "created": "now"}
        sr.save_api_keys(keys + [new])
        s, _ = self.post(self.ports["a"], "/v1/chat/completions", {"messages": []}, key=False,
                         headers={"Authorization": f"Bearer {new['key']}"})
        self.assertEqual(s, 200)
        sr.save_api_keys(keys)
        s, _ = self.post(self.ports["a"], "/v1/chat/completions", {"messages": []}, key=False,
                         headers={"Authorization": f"Bearer {new['key']}"})
        self.assertEqual(s, 401)
        self.assertEqual(self.chat(self.ports["a"])[0], 200, "the remaining key still works")
        # Usage is counted per key (by id; the status never shows a key).
        st = self.status()
        self.assertNotIn(self.key, json.dumps(st))
        mine = [k for k in st["api_keys"] if k["id"] == sr.key_id(self.key)][0]
        self.assertGreater(mine["requests"], 0)
        self.assertEqual(mine["last_ip"], "127.0.0.1")

    def test_11_key_names(self):
        keys = [{"name": "Analyst", "key": "sk-a"}, {"name": "b", "key": "sk-b"}]
        self.assertIs(sr.find_api_key(keys, "analyst"), keys[0])
        self.assertIs(sr.find_api_key(keys, sr.key_id("sk-b")), keys[1])
        self.assertFalse(sr.valid_key_name(""))
        self.assertFalse(sr.valid_key_name("bad/name"))
        self.assertTrue(sr.valid_key_name("claude code@laptop"))

    def test_12_models_report_context(self):
        def get(path):
            req = urllib.request.Request(f"http://127.0.0.1:{self.ports['router']}{path}",
                                         headers={"Authorization": f"Bearer {self.key}"})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, {}
        s, d = get("/v1/models")
        by = {m["id"]: m for m in d["data"]}
        self.assertEqual(by["model-a"]["context_length"], 4096)
        self.assertEqual(by["model-a"]["max_model_len"], 4096)
        self.assertNotIn("context_length", by["model-b"], "no --max-context: no number rather than a guess")
        s, d = get("/v1/models/model-a")
        self.assertEqual((s, d["id"], d["context_length"]), (200, "model-a", 4096))
        self.assertEqual(get("/v1/models/b")[1]["id"], "model-b", "by alias, not the loaded model")
        self.assertEqual(get("/v1/models/nope")[0], 404)

    def test_13_parallel_in_run_config_and_status(self):
        self.assertEqual(self.chat(self.ports["a"])[0], 200)
        self.assertEqual(self.chat(self.ports["b"])[0], 200)
        with open(sr.run_config_path("a")) as f:
            self.assertEqual(json.load(f).get("parallel"), 4, "Strata frontends read the run config's parallel")
        with open(sr.run_config_path("b")) as f:
            self.assertEqual(sr.get_arg(json.load(f)["args"], "--parallel"), "4", "Maya gets the engine flag")
        ms = self.status()["models"]
        self.assertEqual((ms["a"]["parallel"], ms["b"]["parallel"]), (4, 4))
        self.assertEqual(ms["b"]["parallel_running"], 4)




    def raw(self, port: int, head: str, body: bytes = b"") -> tuple[int, str]:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
            c.sendall(head.encode() + b"\r\n" + body)
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = c.recv(65536)
                if not chunk:
                    break
                data += chunk
        return int(data.split(b" ", 2)[1]), data.split(b"\r\n\r\n")[0].decode().lower()

    def test_14_no_key_is_refused_before_the_body(self):
        t0 = time.time()
        st, head = self.raw(self.ports["router"], "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                                                  "Content-Type: application/json\r\nContent-Length: 50000000000\r\n")
        self.assertEqual(st, 401)
        self.assertIn("connection: close", head)
        self.assertLess(time.time() - t0, 5, "answered without waiting for the 50 GB body")

    def test_15_body_over_the_limit(self):
        port = self.ports["router"]
        auth = f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {self.key}\r\n"
        st, head = self.raw(port, auth + f"Content-Length: {3 << 20}\r\n")
        self.assertEqual(st, 413)
        self.assertIn("connection: close", head)
        st, _ = self.raw(port, auth + "Transfer-Encoding: chunked\r\n", b"%x\r\n" % (2 << 20))
        self.assertEqual(st, 413)
        s, _ = self.chat(port, "model-a", content="x" * 1000)
        self.assertEqual(s, 200, "a normal request still goes through")

    def test_16_reload_removes_a_loaded_model(self):
        # Regression (2026-12-07): removing a model from the registry while it was enabled and loaded made
        # reload raise KeyError half-way through, and every later status call failed the same way.
        p, pbe = free_ports(2)
        reg = sr.load_registry()
        reg["models"]["c"] = {**reg["models"]["a"], "name": "Model C", "model_id": "model-c",
                              "port": p, "backend_port": pbe,
                              "profiles": {k: v for k, v in reg["models"]["a"]["profiles"].items() if k != "big"}}
        sr.save_registry(reg)
        s, _ = self.ctl("reload")
        self.assertEqual(s, 200)
        self.ctl("enable", model="c")
        s, d = self.chat(p)
        self.assertEqual(s, 200)
        self.assertEqual(self.status()["router"]["owner"], "c")
        del reg["models"]["c"]
        sr.save_registry(reg)
        s, _ = self.ctl("reload")
        self.assertEqual(s, 200)
        st = self.status()
        self.assertNotIn("c", st["models"])
        self.assertNotEqual(st["router"]["owner"], "c")
        s, _ = self.chat(self.ports["a"])
        self.assertEqual(s, 200, "the others still serve")

    def test_17_profiles_by_name_and_port(self):
        s, d = self.chat(self.ports["router"], "model-a-big")
        self.assertEqual((s, d["model"]), (200, "model-a-big"))
        st = self.status()["models"]["a"]
        self.assertEqual(st["running_profile"], "big")
        self.assertNotEqual(st["profile"], "big", "a request's profile does not change the model's own")
        self.assertEqual(st["profile_ports"], {"big": self.ports["a_big"]})
        self.assertEqual(self.chat(self.ports["router"], "model-a")[1]["model"], "model-a",
                         "the model's own name: back to its own profile")
        self.assertEqual(self.chat(self.ports["a_big"])[1]["model"], "model-a-big", "the profile's port: any name")
        self.assertEqual(self.chat(self.ports["a"], "model-a-big")[1]["model"], "model-a-big",
                         "the model's port, naming the profile")
        self.assertEqual(self.chat(self.ports["router"], "")[1]["model"], "model-a-big",
                         "no name: the loaded model as it runs")
        self.assertEqual(self.status()["models"]["a"]["profile"], st["profile"])
        # a running request on one profile finishes before the other profile is switched in
        out = {}
        t = threading.Thread(target=lambda: out.update(r=self.chat(self.ports["a_big"], content="slow")))
        t.start()
        time.sleep(0.5)
        t0 = time.time()
        s, d = self.chat(self.ports["a"])
        t.join()
        self.assertEqual((out["r"][0], out["r"][1]["model"]), (200, "model-a-big"))
        self.assertEqual((s, d["model"]), (200, "model-a"))
        self.assertGreater(time.time() - t0, 1.0, "the switch waited for the running turn")
        req = urllib.request.Request(f"http://127.0.0.1:{self.ports['router']}/v1/models",
                                     headers={"Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=10) as r:
            by = {m["id"]: m for m in json.loads(r.read())["data"]}
        big = by["model-a-big"]
        self.assertEqual((big["context_length"], big["quant"], big["weights"], big["port"], big["profile"]),
                         (8192, "Q8_0", "model-a-big", self.ports["a_big"], "big"))
        self.assertEqual(by["model-a"]["context_length"], 4096)


    def test_18_metrics_per_client(self):
        keys = sr.load_api_keys()
        other = {"name": "metrics bot", "key": sr.new_api_key(), "created": "now"}
        sr.save_api_keys(keys + [other])
        try:
            self.assertEqual(self.chat(self.ports["a"])[0], 200)
            s, _ = self.post(self.ports["router"], "/v1/chat/completions",
                             {"model": "model-a", "messages": []}, {"Authorization": f"Bearer {other['key']}"},
                             key=False)
            self.assertEqual(s, 200)
            req = urllib.request.Request(f"http://127.0.0.1:{self.ports['a']}/v1/chat/completions",
                                         data=json.dumps({"model": "x", "stream": True, "messages": []}).encode(),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {other['key']}"})
            with urllib.request.urlopen(req, timeout=20) as r:
                r.read()
            time.sleep(0.2)     # the router closes the request after the client has its last byte
            self.ctl("poll")
            with open(sr.engine_log_path("a"), "a") as f:
                f.write(ExpertLogTests.STRATA + ExpertLogTests.PEER + ExpertLogTests.HITS)
            with urllib.request.urlopen(f"http://127.0.0.1:{self.ports['router']}/router/metrics", timeout=5) as r:
                self.assertTrue(r.headers["Content-Type"].startswith("text/plain"))
                pts = parse_lp(r.read().decode())
        finally:
            sr.save_api_keys(keys)
        by = {}
        for m, tags, fields, ts in pts:
            by.setdefault(m, []).append((tags, fields, ts))
        self.assertEqual(len(by["strata_router"]), 1)
        self.assertEqual(by["strata_router"][0][0], {})
        self.assertEqual(by["strata_router"][0][1]["owner"], "a")
        models = {t["model"]: f for t, f, _ in by["strata_model"]}
        self.assertEqual((models["a"]["state"], models["a"]["loaded"]), ("loaded", 1))
        self.assertIsInstance(models["a"]["tok_s"], float, "a float always, or Influx rejects the field")
        self.assertEqual([(t, f["experts_vram_pct"], f["expert_hit_pct"]) for t, f, _ in by["strata_experts"]],
                         [({"model": "a"}, 66.22, 96.7)], "the loaded model only")
        bot = [f for t, f, _ in by["strata_client"] if t["client"] == "metrics bot"][0]
        self.assertEqual((bot["answers"], bot["tokens_in"], bot["tokens_out"], bot["tokens_cached"], bot["inflight"]),
                         (2, 20, 8, 4, 0))
        self.assertIn(("metrics bot", "a"), {(t["client"], t["model"]) for t, _, _ in by["strata_client_model"]})
        reqs = [(t, f) for t, f, ts in by["strata_request"] if t["client"] == "metrics bot"]
        self.assertEqual(sorted(t["stream"] for t, _ in reqs), ["json", "stream"])
        st = [f for t, f in reqs if t["stream"] == "stream"][0]
        self.assertEqual((st["tokens_in"], st["tokens_out"], st["tokens_cached"], st["decode_tok_s"]),
                         (10, 5, 4, 50.0))
        self.assertTrue(all(ts for _, _, ts in by["strata_request"]), "requests carry their own time")
        self.assertTrue(all(t["endpoint"] == "chat" and t["status"] == "200" for t, _ in reqs))
        with urllib.request.urlopen(f"http://127.0.0.1:{self.ports['router']}/router/metrics?window=0",
                                    timeout=5) as r:
            self.assertNotIn("strata_request", r.read().decode(), "nothing finished in a zero window")
        mine = [k for k in self.status()["api_keys"] if k["id"] == sr.key_id(self.key)][0]
        self.assertGreater(mine["in"], 0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
