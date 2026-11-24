"""Unit tests for the pure logic: where experts go, what loads, what is listed.

    python3 -m unittest discover -s tests
"""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import model_lib as ml                 # noqa: E402
import strata_manager as sm            # noqa: E402
import strata_profiles as sp           # noqa: E402

G = sp.GIB


def _table(gate="IQ3_XXS", down="IQ4_XS", layers=3, **meta):
    t = ml.GgufTable(arch="qwen35moe")
    t.meta = {"general.architecture": "qwen35moe", "qwen35moe.attention.key_length": 256,
              "qwen35moe.ssm.state_size": 128, "qwen35moe.ssm.conv_kernel": 4,
              "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8,
              "qwen35moe.embedding_length": 3072, "qwen35moe.block_count": 49,
              "qwen35moe.nextn_predict_layers": 1, "qwen35moe.full_attention_interval": 4,
              "qwen35moe.attention.head_count_kv": 2, **meta}
    for i in range(layers):
        g = gate[i] if isinstance(gate, list) else gate
        d = down[i] if isinstance(down, list) else down
        t.tensors[f"blk.{i}.ffn_gate_exps.weight"] = (ml.GGML_IDS[g], 100)
        t.tensors[f"blk.{i}.ffn_up_exps.weight"] = (ml.GGML_IDS[g], 100)
        t.tensors[f"blk.{i}.ffn_down_exps.weight"] = (ml.GGML_IDS[d], 100)
        t.tensors[f"blk.{i}.attn_qkv.weight"] = (8, 10)
    return t


class Compat(unittest.TestCase):
    def test_supported_layout_loads(self):
        c = ml.strata_compat(_table())
        self.assertTrue(c.ok, c.problems)
        self.assertEqual(c.layers, 3)
        self.assertEqual(c.expert_bytes, 900)
        self.assertEqual(c.dense_bytes, 30)

    def test_q4k_down_is_refused_per_layer(self):
        # Unsloth's UD-Q4_K_XL: Q4_K is a gate/up type but not a down type.
        c = ml.strata_compat(_table(gate="Q4_K", down=["Q4_K", "Q5_K", "Q4_K"]))
        self.assertFalse(c.ok)
        self.assertEqual(ml.summarize_problems(c.problems),
                         ["down Q4_K is not a type the expert kernels take (2 layers: 0,2)"])

    def test_iq1s_gate_is_refused(self):
        self.assertFalse(ml.strata_compat(_table(gate="IQ1_S")).ok)

    def test_other_architecture_names_the_reason(self):
        t = _table()
        t.arch = "llama"
        c = ml.strata_compat(t)
        self.assertFalse(c.ok)
        self.assertIn("no Strata engine path", c.problems[0])

    def test_geometry_guard(self):
        c = ml.strata_compat(_table(**{"qwen35moe.attention.key_length": 128}))
        self.assertFalse(c.ok)

    def test_kv_per_token_matches_strata_doc(self):
        # QWEN36.md: 45 KB/token for Qwen3.6-35B-A3B (40 layers + 1 MTP, interval 4)
        t = _table(**{"qwen35moe.block_count": 41})
        self.assertEqual(sp.kv_bytes_per_token(t), 11 * 2 * 2 * 256 * 4)


class Tiers(unittest.TestCase):
    def plan(self, experts, peer=32 * G, ram=20 * G, file_=True, ctx=32768):
        return sp.plan_tiers(experts * G, 6 * G, G, ctx * 53248, 32 * G, peer, ram, file_)

    def test_one_gpu(self):
        self.assertEqual(self.plan(18).mode, "one-gpu")

    def test_peer_when_one_card_is_short(self):
        p = self.plan(48)
        self.assertEqual(p.mode, "peer")
        self.assertEqual(p.main_experts + p.peer_experts, 48 * G)
        self.assertEqual(p.host_experts, 0)

    def test_no_peer_card_falls_to_hybrid(self):
        p = self.plan(48, peer=None, ram=200 * G)
        self.assertEqual(p.mode, "hybrid")

    def test_bigger_than_vram_and_ram_needs_the_file(self):
        p = self.plan(117)
        self.assertEqual(p.mode, "hybrid-file")
        self.assertGreater(p.vram_share, 0.3)
        self.assertLess(p.vram_share, 0.6)

    def test_without_the_file_it_does_not_fit(self):
        self.assertEqual(self.plan(117, file_=False).mode, "no-fit")

    def test_huge_context_leaves_no_room(self):
        self.assertEqual(self.plan(10, ctx=600_000).mode, "no-fit")


class Profiles(unittest.TestCase):
    def test_round_trip(self):
        profs = {"default": sp.Profile(name="default", variant="ST-IQ3X4", context=65536,
                                       peer_gpu="1", sampling={"temperature": 0.6, "top_k": 20},
                                       note='quote " and backslash \\'),
                 "stream": sp.Profile(name="stream", offload=True, numa="interleave", env={"X": "1"},
                                      args=["--hybrid-rows", "64"])}
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
            f.write(sp.dump_profiles(profs, "header\nline two"))
        try:
            back = sp.load_profiles(f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual(back, profs)

    def test_unknown_key_is_an_error(self):
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
            f.write("[default]\npeer_gpus = \"1\"\n")
        try:
            with self.assertRaises(ValueError):
                sp.load_profiles(f.name)
        finally:
            os.unlink(f.name)

    def test_legacy_expert_file_key_means_offload(self):
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
            f.write("[stream]\nexpert_file = true\n")
        try:
            self.assertTrue(sp.load_profiles(f.name)["stream"].offload)
        finally:
            os.unlink(f.name)

    def test_bad_numa_is_an_error(self):
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
            f.write("[x]\nnuma = \"both\"\n")
        try:
            with self.assertRaises(ValueError):
                sp.load_profiles(f.name)
        finally:
            os.unlink(f.name)

    def test_tiers_label(self):
        self.assertEqual(sp.Profile(gpu="0", peer_gpu="1", offload=True).tiers(), "GPU0+GPU1+ram/nvme")


class Overrides(unittest.TestCase):
    def test_fields_env_and_args(self):
        p = sp.Profile(args=["--hybrid-rows", "128"])
        for item in ("context=16384", "offload=yes", "peer_gpu=off", "expert_vram_gib=12.5",
                     "env.STRATA_Q36_CHUNK=512", "arg.--hybrid-rows=32", "arg.--no-graph="):
            sm._apply_override(p, item)
        self.assertEqual((p.context, p.offload, p.peer_gpu, p.expert_vram_gib),
                         (16384, True, "", 12.5))
        self.assertEqual(p.env, {"STRATA_Q36_CHUNK": "512"})
        self.assertEqual(p.args, ["--hybrid-rows", "32", "--no-graph"])

    def test_unknown_key_dies(self):
        with self.assertRaises(SystemExit):
            sm._apply_override(sp.Profile(), "peer_gpus=1")

    def test_vary_is_a_cartesian_product(self):
        self.assertEqual(sm._vary_combos(["mtp=0,2", "numa=|interleave"]),
                         [["mtp=0", "numa="], ["mtp=0", "numa=interleave"],
                          ["mtp=2", "numa="], ["mtp=2", "numa=interleave"]])
        self.assertEqual(sm._vary_combos([]), [[]])


def _gguf(path, arch="qwen35moe"):
    """A minimal valid GGUF: one string KV, one tensor."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = s("general.architecture") + struct.pack("<I", 8) + s(arch)
    ti = s("blk.0.ffn_gate_exps.weight") + struct.pack("<I", 1) + struct.pack("<Q", 32) \
        + struct.pack("<IQ", 8, 0)
    head = struct.pack("<IIQQ", 0x46554747, 3, 1, 1) + kv + ti
    pad = (-len(head)) % 32
    with open(path, "wb") as f:
        f.write(head + b"\0" * pad + b"\x01" * 34)


class Scanning(unittest.TestCase):
    def test_st_tag_is_a_variant(self):
        self.assertEqual(ml._variant_of("", "Ornith-1.5-122B-ST-IQ3X4.gguf"), "ST-IQ3X4")
        self.assertEqual(ml._variant_of("UD-Q4_K_XL", "M-UD-Q4_K_XL-00001-of-00003.gguf"), "UD-Q4_K_XL")

    def test_table_reads_types_and_sizes(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m-Q8_0.gguf")
            _gguf(p)
            t = ml.gguf_table([p])
            self.assertEqual(t.arch, "qwen35moe")
            self.assertEqual(t.tensors["blk.0.ffn_gate_exps.weight"], (8, 34))

    def _repo(self, hub, repo, snaps):
        """snaps: {revision: [files]}; the first revision is refs/main."""
        base = os.path.join(hub, "hub", "models--" + repo.replace("/", "--"))
        for rev, files in snaps.items():
            for name in files:
                p = os.path.join(base, "snapshots", rev, name)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                _gguf(p)
        os.makedirs(os.path.join(base, "refs"), exist_ok=True)
        with open(os.path.join(base, "refs", "main"), "w") as f:
            f.write(next(iter(snaps)))

    def test_older_snapshot_quants_are_listed(self):
        with tempfile.TemporaryDirectory() as a:
            self._repo(a, "u/M-GGUF", {"new": ["M-IQ3_XXS.gguf"], "old": ["Q4_K_M/M-Q4_K_M-00001-of-00001.gguf"]})
            m = ml.scan_all([a])[0]
            self.assertEqual(sorted(m.variants), ["IQ3_XXS", "Q4_K_M"])
            self.assertTrue(ml.variant_files(m, "Q4_K_M")[0].endswith("M-Q4_K_M-00001-of-00001.gguf"))

    def test_second_cache_quant_keeps_its_own_snapshot(self):
        # The merge must keep a quant from the second cache's *older* snapshot.
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self._repo(a, "u/M-GGUF", {"r1": ["M-Q8_0.gguf"]})
            self._repo(b, "u/M-GGUF", {"r2": ["M-IQ3_XXS.gguf"], "r0": ["M-Q4_K_M.gguf"]})
            ms = ml.scan_all([a, b])
            self.assertEqual(len(ms), 1)
            m = ms[0]
            self.assertEqual(sorted(m.variants), ["IQ3_XXS", "Q4_K_M", "Q8_0"])
            for v in m.variants:
                f = ml.variant_files(m, v)
                self.assertTrue(f and os.path.exists(f[0]), v)

    def test_local_models_folder(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "Big"))
            _gguf(os.path.join(d, "Big", "Big-ST-IQ3X4.gguf"))
            ms = ml.scan_all([], d)
            self.assertEqual(ms[0].repo_id, "local/Big")
            self.assertEqual(list(ms[0].variants), ["ST-IQ3X4"])


if __name__ == "__main__":
    unittest.main()
