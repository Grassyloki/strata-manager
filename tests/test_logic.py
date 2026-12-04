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
        cls.ports = dict(zip(("router", "a", "b", "a_be", "b_be"), free_ports(5)))
        for k, api in (("a", "strata"), ("b", "maya")):
            with open(os.path.join(sr.CONFIG_DIR, f"{k}.json"), "w") as f:
                json.dump({"exe": "/bin/true", "args": ["--max-context", "4096"] if k == "a" else [],
                           "model_name": f"model-{k}", "api": api}, f)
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
        self.assertEqual(len(lines), 6)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
