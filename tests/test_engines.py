"""strata_engines: version checks and stage -> promote -> rollback, offline (a local git upstream, a fake release)."""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_logic  # noqa: E402,F401  -- sets up the sandbox (STRATA_MGR_* in a temp folder) before the imports below
import strata_engines as se  # noqa: E402
import strata_registry as sr  # noqa: E402

GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def git(cwd, *a):
    subprocess.run(["git", "-C", cwd, *a], check=True, capture_output=True, env={**os.environ, **GIT_ENV})


def tarball(path, files: dict, extra=None):
    with tarfile.open(path, "w:gz") as t:
        for name, data in files.items():
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode = len(data), 0o755
            t.addfile(ti, io.BytesIO(data))
        for ti in extra or []:
            t.addfile(ti)


class VersionTests(unittest.TestCase):
    def test_vkey_and_dirs(self):
        self.assertLess(se.vkey("v0.2.9"), se.vkey("v0.2.22"))
        self.assertLess(se.vkey("v1.1.81-rc1"), se.vkey("v1.1.81"))
        self.assertEqual(se.fmt_dir("strata-v{nodots}", "v0.2.22"), "strata-v0222")
        self.assertEqual(se.fmt_dir("maya-{nodots}", "v1.1.93"), "maya-1193")
        self.assertEqual(se.new_key("strata-0222", "v0.2.22", "v0.2.25"), "strata-0225")
        self.assertEqual(se.new_key("maya", "v1.1.81", "v1.1.93"), "maya-1193")

    def test_relocate_whole_components_only(self):
        m = {"/a/eng-v1": "/a/eng-v2"}
        self.assertEqual(se.relocate(["/a/eng-v1/x", "/a/eng-v1", "/a/eng-v10/x", "--flag"], m),
                         ["/a/eng-v2/x", "/a/eng-v2", "/a/eng-v10/x", "--flag"])

    def test_sums(self):
        h = "a" * 64
        self.assertEqual(se._sums(f"{h}  dir/file.tar.gz\n{h} *other\nnoise"), {"file.tar.gz": h, "other": h})


class ExtractTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_refuses_escapes_and_links(self):
        for bad in ("../evil", "/etc/evil"):
            p = os.path.join(self.d, "bad.tgz")
            tarball(p, {bad: b"x"})
            with self.assertRaises(se.EngineError):
                se.safe_extract(p, os.path.join(self.d, "out"))
        link = tarfile.TarInfo("ln")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        p = os.path.join(self.d, "link.tgz")
        tarball(p, {}, [link])
        with self.assertRaises(se.EngineError):
            se.safe_extract(p, os.path.join(self.d, "out"))
        self.assertFalse(os.path.exists(os.path.join(self.d, "evil")))

    def test_strip(self):
        p = os.path.join(self.d, "ok.tgz")
        tarball(p, {"top/bin/strata": b"\x7fELF", "top/BUILD.json": b"{}"})
        self.assertEqual(sorted(se.safe_extract(p, os.path.join(self.d, "o"), strip=1)), ["BUILD.json", "bin/strata"])
        self.assertTrue(os.access(os.path.join(self.d, "o", "bin", "strata"), os.X_OK))


class StageTests(unittest.TestCase):
    """An engine at v1.0.0 with a local patch and a prebuilt asset; stage v1.1.0, promote, roll back."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        up = os.path.join(self.d, "upstream")
        os.makedirs(up)
        git(up, "init", "-q", "-b", "main")
        with open(os.path.join(up, "serve.py"), "w") as f:
            f.write("print('v1')\n")
        with open(os.path.join(up, "requirements.txt"), "w") as f:
            f.write("regex\n")
        git(up, "add", ".")
        git(up, "commit", "-q", "-m", "one")
        git(up, "tag", "v1.0.0")
        with open(os.path.join(up, "data.txt"), "w") as f:
            f.write("new data\n")
        git(up, "add", ".")
        git(up, "commit", "-q", "-m", "two")
        git(up, "tag", "v1.1.0")
        self.eng = os.path.join(self.d, "engines")
        os.makedirs(self.eng)
        self.old = os.path.join(self.eng, "eng-v100")
        subprocess.run(["git", "clone", "-q", up, self.old], check=True, capture_output=True,
                       env={**os.environ, **GIT_ENV})
        git(self.old, "checkout", "-q", "--detach", "v1.0.0")
        with open(os.path.join(self.old, "serve.py"), "a") as f:        # a local patch
            f.write("print('patched')\n")
        os.makedirs(os.path.join(self.eng, "eng-100-bin"))
        open(os.path.join(self.eng, "eng-100-bin", "eng"), "w").close()
        rel = os.path.join(self.d, "release")
        os.makedirs(rel)
        tarball(os.path.join(rel, "eng-1.1.0-linux.tar.gz"), {"eng": b"binary", "engine-component.json":
                                                               b'{"version": "1.1"}'})
        with open(os.path.join(rel, "eng-1.1.0-linux.tar.gz"), "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        with open(os.path.join(rel, "SHA256SUMS.txt"), "w") as f:
            f.write(f"{h}  eng-1.1.0-linux.tar.gz\n")
        self.release = {"assets": [{"name": n, "browser_download_url": "file://" + os.path.join(rel, n)}
                                   for n in os.listdir(rel)]}
        os.makedirs(sr.CONFIG_DIR, exist_ok=True)
        self.cfg = os.path.join(sr.CONFIG_DIR, "eng-base.json")
        with open(self.cfg, "w") as f:
            json.dump({"exe": os.path.join(self.eng, "eng-100-bin", "eng"), "cwd": self.old,
                       "args": ["--profile", os.path.join(self.old, "serve.py")]}, f)
        self.reg = {"router": {"port": 18000},
                    "engines": {"e": {"python": sys.executable, "server": ["serve.py"], "cwd": self.old,
                                      "engine_arg": "x", "api": "strata",
                                      "source": {"repo": "o/r", "dir": "eng-v{nodots}",
                                                 "assets": [{"pattern": "eng-*-linux.tar.gz",
                                                             "dir": "eng-{nodots}-bin"}],
                                                 "build": [["sh", "-c", "echo built > built.txt"]]}}},
                    "models": {"m": {"engine": "e", "port": 18001, "backend_port": 18002, "gpus": [],
                                     "default_profile": "p",
                                     "profiles": {"p": {"config": "configs/eng-base.json"},
                                                  "q": {"extends": "p"}}}}}
        sr.save_registry(self.reg)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)
        for f in ("eng-base-110.json",):          # a promotion's config: the next test must write its own
            try:
                os.remove(os.path.join(sr.CONFIG_DIR, f))
            except OSError:
                pass

    def test_report_flags_an_update(self):
        rows = se.report(self.reg, {"o/r": {"tag": "v1.1.0"}})
        self.assertEqual((rows[0]["running"], rows[0]["state"], rows[0]["dirty"]), ("v1.0.0", "update", True))
        self.assertEqual(se.report(self.reg, {"o/r": {"tag": "v1.0.0"}})[0]["state"], "current")
        self.reg["engines"]["e"]["source"]["hold"] = "lab first"
        self.assertEqual(se.report(self.reg, {"o/r": {"tag": "v1.1.0"}})[0]["state"], "held")

    def test_stage_promote_rollback(self):
        quiet = lambda *a, **k: None  # noqa: E731
        nk = se.stage(self.reg, "e", to="v1.1.0", log=quiet, fetch_release=lambda t: self.release)
        self.assertEqual(nk, "e-110")
        new = os.path.join(self.eng, "eng-v110")
        with open(os.path.join(new, "serve.py")) as f:
            self.assertIn("patched", f.read(), "the local patch came along")
        self.assertTrue(os.path.exists(os.path.join(new, "data.txt")))
        self.assertTrue(os.path.exists(os.path.join(new, "built.txt")), "the build step ran")
        with open(os.path.join(self.eng, "eng-110-bin", "eng")) as f:
            self.assertEqual(f.read(), "binary")
        reg = sr.load_registry()
        self.assertEqual(reg["engines"]["e-110"]["cwd"], new)
        self.assertEqual(reg["models"]["m"]["engine"], "e", "staging moves no model")
        # stage again: reuses the checkout
        se.stage(reg, "e", to="v1.1.0", log=quiet, fetch_release=lambda t: self.release)

        moved = se.promote(reg, "e", "e-110", log=quiet)
        self.assertEqual(moved, ["m"])
        reg = sr.load_registry()
        m = reg["models"]["m"]
        self.assertEqual(m["engine"], "e-110")
        self.assertEqual(m["profiles"]["p"]["config"], "configs/eng-base-110.json")
        with open(sr.resolve(m["profiles"]["p"]["config"])) as f:
            cfg = json.load(f)
        self.assertEqual(cfg["exe"], os.path.join(self.eng, "eng-110-bin", "eng"))
        self.assertEqual(cfg["args"][1], os.path.join(new, "serve.py"))
        with open(self.cfg) as f:
            self.assertEqual(json.load(f)["cwd"], self.old, "the old base config is untouched")
        states = {r["engine"]: r["state"] for r in se.report(reg, {"o/r": {"tag": "v1.1.0"}})}
        self.assertEqual(states["e"], "replaced", "promoted: the old engine is the rollback target, not 'staged'")

        se.rollback(reg, ["m"], log=quiet)
        reg = sr.load_registry()
        self.assertEqual(reg["models"]["m"]["engine"], "e")
        states = {r["engine"]: r["state"] for r in se.report(reg, {"o/r": {"tag": "v1.1.0"}})}
        self.assertEqual(states["e"], "staged", "rolled back: the staged one waits again")
        self.assertEqual(reg["models"]["m"]["profiles"]["p"]["config"], "configs/eng-base.json")
        self.assertNotIn(se.PREV_KEY, reg["models"]["m"])

    def test_remove_and_prune(self):
        quiet = lambda *a, **k: None  # noqa: E731
        se.stage(self.reg, "e", to="v1.1.0", log=quiet, fetch_release=lambda t: self.release)
        reg = sr.load_registry()
        se.promote(reg, "e", "e-110", log=quiet)
        reg = sr.load_registry()
        self.assertEqual(se.unused(reg), [], "e is the rollback target, e-110 runs m")
        with self.assertRaises(se.EngineError):
            se.remove(reg, ["e"], log=quiet)
        se.rollback(reg, ["m"], log=quiet)
        reg = sr.load_registry()
        self.assertEqual(se.unused(reg), ["e-110"])
        said = []
        self.assertEqual(se.remove(reg, se.unused(reg), log=said.append), ["e-110"])
        self.assertNotIn("e-110", sr.load_registry()["engines"])
        self.assertIn(os.path.join(self.eng, "eng-v110"), said[0], "it says which folders stay on disk")
        self.assertTrue(os.path.isdir(os.path.join(self.eng, "eng-v110")), "the folders do stay")
        self.assertIn("e-110", json.load(open(sr.history()[0]))["engines"], "the history has it")

    def test_promote_refuses_missing_files(self):
        quiet = lambda *a, **k: None  # noqa: E731
        se.stage(self.reg, "e", to="v1.1.0", log=quiet, fetch_release=lambda t: self.release)
        reg = sr.load_registry()
        os.unlink(os.path.join(self.eng, "eng-110-bin", "eng"))
        with self.assertRaises(se.EngineError) as cm:
            se.promote(reg, "e", "e-110", log=quiet)
        self.assertIn("eng-110-bin/eng", str(cm.exception))
        self.assertEqual(sr.load_registry()["models"]["m"]["engine"], "e")

    def test_bad_checksum_installs_nothing(self):
        rel = self.release["assets"]
        sums = next(a for a in rel if a["name"].startswith("SHA256SUMS"))["browser_download_url"][7:]
        with open(sums, "w") as f:
            f.write("0" * 64 + "  eng-1.1.0-linux.tar.gz\n")
        with self.assertRaises(se.EngineError):
            se.stage(self.reg, "e", to="v1.1.0", log=lambda *a, **k: None, fetch_release=lambda t: self.release)
        self.assertFalse(os.path.exists(os.path.join(self.eng, "eng-110-bin", "eng")))
        self.assertNotIn("e-110", sr.load_registry()["engines"])

    def test_conflicting_patch_stops_and_blocks_a_rerun(self):
        quiet = lambda *a, **k: None  # noqa: E731
        up = os.path.join(self.d, "upstream")
        with open(os.path.join(up, "serve.py"), "w") as f:          # upstream rewrites the patched line
            f.write("print('v2 rewritten')\n")
        git(up, "commit", "-q", "-am", "three")
        git(up, "tag", "v1.2.0")
        with self.assertRaises(se.EngineError) as cm:
            se.stage(self.reg, "e", to="v1.2.0", log=quiet, fetch_release=lambda t: self.release)
        self.assertIn("do not apply", str(cm.exception))
        with self.assertRaises(se.EngineError) as cm:
            se.stage(self.reg, "e", to="v1.2.0", log=quiet, fetch_release=lambda t: self.release)
        self.assertIn("unresolved", str(cm.exception))
        self.assertNotIn("e-120", sr.load_registry()["engines"])

    def test_not_newer_or_held(self):
        with self.assertRaises(se.EngineError):
            se.stage(self.reg, "e", to="v1.0.0", log=lambda *a, **k: None)
        self.reg["engines"]["e"]["source"]["hold"] = "lab first"
        with self.assertRaises(se.EngineError):
            se.stage(self.reg, "e", to="v1.1.0", log=lambda *a, **k: None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
