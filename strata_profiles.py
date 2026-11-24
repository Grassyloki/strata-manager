"""
strata_profiles.py — launch profiles and expert-tier planning for strata_manager.py.

A launch is (model, variant, profile, port). A profile is a handful of plain
settings kept per model in `<PROFILE_DIR>/<model>/profiles.toml`, so it can be
edited by hand and versioned beside the run configs the manager writes from
it. A model with no file gets profiles derived from its own GGUF and this
box's GPUs (`auto_profiles`), and `profiles <model> --init` writes those out as
a starting point.

The other half of this module is the arithmetic behind those defaults: where
the routed experts go. On Strata's Qwen3.6 engine path they go, in order:

  1. the main card's VRAM (everything else -- dense weights, KV, buffers --
     lives there too);
  2. the peer card's VRAM, read in place over NVLink/P2P
     (STRATA_Q36_PEER_GPU, from patches/strata-q36-expert-tiers.patch);
  3. host memory, as the hybrid mode's CPU pool and slot swaps -- either RAM
     (upstream: pinned, every expert) or a file mapped through the page cache
     (STRATA_Q36_EXPERT_FILE), which lets a model run whose experts are larger
     than RAM by streaming the cold ones from the drive.

Both tier variables are read by the patched engine only; upstream Strata
ignores them and places experts as it always has.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields

GIB = 1 << 30

# What the Qwen3.6 path keeps on the main card besides experts, dense weights
# and KV: activations, attention scratch, prompt-chunk buffers, the MTP block,
# the CUDA context. Measured on Ornith-1.5-122B at 64K: 17.75 GiB in use before
# the experts = 6.3 dense + 3.3 KV + 3.8 packed Q8_0 copies (which the engine
# gives back when that makes the experts fit) + ~4.4 of this.
ENGINE_OVERHEAD = int(4.5 * GIB)
ENGINE_RESERVE = 768 << 20          # the engine's own VRAM reserve
PEER_RESERVE = 1024 << 20           # STRATA_Q36_PEER_RESERVE_MIB default
# Host RAM the OS, page cache churn and the other model servers on this box
# need left over before an all-RAM hybrid is considered safe.
RAM_HEADROOM = 6 * GIB


# =============================================================================
# PROFILES
# =============================================================================

@dataclass
class Profile:
    name: str = "default"
    variant: str = ""             # quant; "" = the best compatible one
    context: int = 32768
    mtp: int = 2                  # MTP draft tokens; 0 = no draft layer
    parallel: int = 1             # requests decoded together (engine caps 8)
    gpu: str = "0"                # main card, as nvidia-smi numbers it
    peer_gpu: str = ""            # second card for experts; "" = off
    # Experts that do not fit VRAM live in RAM and on the drive: the hybrid
    # mode, with VRAM as an adaptive cache of the hottest experts.
    offload: bool = False
    # Where the offloaded experts are read from: "gguf" -- the model file's own
    # mapping (no extra disk, page cache over the GGUF) -- or "copy", a file
    # in the engine's layout written once to EXPERT_CACHE_DIR.
    offload_store: str = "gguf"
    # NUMA policy for the server and engine: "" (the kernel's), "interleave"
    # (pages and threads over both nodes), or "node0" / "node1".
    numa: str = ""
    expert_vram_gib: float = 0.0  # main card's expert budget; 0 = engine auto
    pool_workers: int = 0         # CPU expert threads; 0 = engine default
    # Strata unloads after this long idle and reloads on the next request; 0 =
    # never. 300 matches Unsloth Studio's TTL, so idle VRAM goes back to ~0
    # and the two can share the cards.
    idle_unload_s: int = 300
    sampling: dict = field(default_factory=dict)
    env: dict = field(default_factory=dict)
    args: list = field(default_factory=list)
    note: str = ""

    def tiers(self) -> str:
        parts = [f"GPU{self.gpu}"]
        if self.peer_gpu != "":
            parts.append(f"+GPU{self.peer_gpu}")
        if self.offload:
            parts.append("+ram/nvme")
        return "".join(parts)


_PROFILE_FIELDS = {f.name for f in fields(Profile)}


def profile_path(profile_dir: str, safe_model: str) -> str:
    return os.path.join(profile_dir, safe_model, "profiles.toml")


def load_profiles(path: str) -> dict[str, Profile]:
    """Profiles from a TOML file: one table per profile. Unknown keys are an
    error, not ignored -- a misspelt `peer_gpu` silently doing nothing is
    exactly the failure a hand-edited file invites."""
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    out: dict[str, Profile] = {}
    for name, tab in doc.items():
        if not isinstance(tab, dict):
            raise ValueError(f"{path}: top-level key {name!r} is not a profile table")
        if "expert_file" in tab:            # the field's first name
            tab = dict(tab)
            tab.setdefault("offload", tab.pop("expert_file"))
        bad = set(tab) - _PROFILE_FIELDS
        if bad:
            raise ValueError(f"{path}: [{name}] has unknown key(s): {', '.join(sorted(bad))}")
        p = Profile(name=name, **{k: v for k, v in tab.items() if k != "name"})
        p.gpu, p.peer_gpu = str(p.gpu), str(p.peer_gpu)
        if p.offload_store not in ("gguf", "copy"):
            raise ValueError(f"{path}: [{name}] offload_store must be \"gguf\" or \"copy\"")
        if p.numa not in ("", "interleave", "node0", "node1"):
            raise ValueError(f"{path}: [{name}] numa must be \"\", \"interleave\", \"node0\" or \"node1\"")
        out[name] = p
    return out


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + "}"
    raise TypeError(type(v))


def dump_profiles(profiles: dict[str, Profile], header: str = "") -> str:
    """TOML for `profiles`, every field written so the file documents itself."""
    lines = [f"# {line}" if line else "#" for line in header.splitlines()]
    defaults = Profile()
    for p in profiles.values():
        lines.append("")
        lines.append(f"[{p.name}]")
        if p.note:
            lines.append(f"note = {_toml_value(p.note)}")
        for f in fields(Profile):
            if f.name in ("name", "note"):
                continue
            v = getattr(p, f.name)
            if f.name in ("env", "args", "sampling") and not v and v == getattr(defaults, f.name):
                continue
            lines.append(f"{f.name} = {_toml_value(v)}")
    return "\n".join(lines) + "\n"


# =============================================================================
# EXPERT TIERS
# =============================================================================

def kv_bytes_per_token(tab) -> int:
    """KV bytes per context token on the Qwen3.6 path: fp32 K and V for each
    full-attention layer plus the MTP block (QWEN36.md: 45 KB/token on 35B)."""
    n_layers = int(tab.num("block_count", 0) or 0)
    mtp = int(tab.num("nextn_predict_layers", 0) or 0)
    interval = int(tab.num("full_attention_interval", 4) or 4)
    heads_kv = int(tab.num("attention.head_count_kv", 2) or 2)
    head_dim = int(tab.num("attention.key_length", 256) or 256)
    attn_layers = (n_layers - mtp) // interval + mtp
    return attn_layers * 2 * heads_kv * head_dim * 4


@dataclass
class TierPlan:
    mode: str              # "one-gpu", "peer", "hybrid", "hybrid-file", "no-fit"
    main_experts: int      # bytes of experts on the main card
    peer_experts: int      # bytes on the peer card
    host_experts: int      # bytes the host arena holds (hybrid: all of them)
    vram_share: float      # fraction of experts resident in some VRAM
    kv: int
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        g = lambda b: f"{b / GIB:.1f}G"
        if self.mode == "one-gpu":
            return f"all experts on the main GPU ({g(self.main_experts)})"
        if self.mode == "peer":
            return (f"all experts in VRAM: {g(self.main_experts)} main + "
                    f"{g(self.peer_experts)} peer (NVLink)")
        if self.mode.startswith("hybrid"):
            where = "a mapped file (page cache + drive)" if self.mode == "hybrid-file" else "RAM"
            return (f"hybrid: {self.vram_share:.0%} of experts in VRAM, the rest "
                    f"on the CPU pool from {where} ({g(self.host_experts)})")
        return "does not fit"


def plan_tiers(expert_bytes: int, dense_bytes: int, max_layer: int, kv: int,
               main_free: int, peer_free: int | None, ram_avail: int,
               allow_file: bool = True) -> TierPlan:
    """Where the experts would go, given free memory now.

    `peer_free` None means no peer card. The engine decides the final split
    itself at load; this is the same rule, so a plan can be shown -- and a
    profile chosen -- before anything is loaded.
    """
    room_main = main_free - dense_bytes - kv - ENGINE_OVERHEAD - ENGINE_RESERVE
    notes = []
    if room_main <= 0:
        return TierPlan("no-fit", 0, 0, 0, 0.0, kv,
                        ["dense weights + KV + buffers alone exceed the main GPU: "
                         "shorten the context"])
    if expert_bytes <= room_main:
        return TierPlan("one-gpu", expert_bytes, 0, 0, 1.0, kv)
    peer_room = max(0, (peer_free or 0) - PEER_RESERVE) if peer_free is not None else 0
    if peer_room and expert_bytes + max_layer <= room_main + peer_room:
        main_part = min(expert_bytes, room_main)
        return TierPlan("peer", main_part, expert_bytes - main_part, 0, 1.0, kv)
    # Hybrid: slots in whatever VRAM is left after two staging buffers, and
    # every expert in host memory.
    staging = 2 * max_layer
    slot_room = max(0, room_main - staging) + max(0, peer_room - max_layer)
    share = min(1.0, slot_room / expert_bytes) if expert_bytes else 1.0
    if expert_bytes + RAM_HEADROOM <= ram_avail:
        return TierPlan("hybrid", 0, 0, expert_bytes, share, kv)
    if not allow_file:
        notes.append("experts exceed free RAM and the file tier is off: "
                     "the host would swap")
        return TierPlan("no-fit", 0, 0, expert_bytes, share, kv, notes)
    cold = expert_bytes * (1 - share)
    if cold > ram_avail - RAM_HEADROOM:
        notes.append(f"the {cold / GIB:.0f}G of experts outside VRAM exceed free "
                     "RAM: misses are read from the drive (slow)")
    return TierPlan("hybrid-file", 0, 0, expert_bytes, share, kv, notes)


def auto_profiles(tab, compat, gpus: list[dict], ram_avail: int,
                  variant: str, sampling: dict) -> dict[str, Profile]:
    """Starting profiles for one model on this box, from its GGUF and the GPUs.

    `gpus` are nvidia-smi records (index, total_mb). Uses total, not free,
    memory: a profile describes the machine, not whatever happens to be
    loaded at the moment it is written.
    """
    kvt = kv_bytes_per_token(tab)
    ctx_max = int(tab.num("context_length", 262144) or 262144)
    total = lambda g: int(g["total_mb"]) << 20
    main = gpus[0] if gpus else {"index": 0, "total_mb": 32768}
    peer = gpus[1] if len(gpus) > 1 else None
    max_layer = max(1, compat.expert_bytes // max(1, compat.layers))
    profs: dict[str, Profile] = {}

    def best_ctx(peer_on: bool, file_ok: bool, want_mode: set[str]) -> int:
        for ctx in (262144, 131072, 65536, 32768, 16384, 8192):
            if ctx > ctx_max:
                continue
            p = plan_tiers(compat.expert_bytes, compat.dense_bytes, max_layer,
                           kvt * ctx, total(main),
                           total(peer) if (peer and peer_on) else None,
                           ram_avail, file_ok)
            if p.mode in want_mode:
                return ctx
        return 0

    common = dict(variant=variant, sampling=dict(sampling), gpu=str(main["index"]))
    ctx = best_ctx(False, False, {"one-gpu"})
    if ctx:
        profs["default"] = Profile(name="default", context=min(ctx, 65536),
                                   note="every expert on one GPU", **common)
    if peer:
        ctx = best_ctx(True, False, {"one-gpu", "peer"})
        if ctx:
            name = "peer" if profs else "default"
            profs[name] = Profile(name=name, context=min(ctx, 65536),
                                  peer_gpu=str(peer["index"]),
                                  note="experts across both GPUs over NVLink, nothing on the CPU",
                                  **common)
            if ctx >= 131072 and min(ctx, 65536) < ctx:
                profs["peer-long"] = Profile(name="peer-long", context=ctx,
                                             peer_gpu=str(peer["index"]),
                                             note="the peer layout at the longest context that still fits",
                                             **common)
    # Always offer the streaming layout: it is what runs a bigger quant than
    # VRAM, and what a long context falls back to.
    profs["stream"] = Profile(
        name="stream", context=131072 if ctx_max >= 131072 else ctx_max,
        peer_gpu=str(peer["index"]) if peer else "", offload=True,
        note="hybrid: hot experts cached in VRAM (both GPUs), the rest on the "
             "CPU pool read through the page cache from a file on disk",
        **common)
    if "default" not in profs:
        profs = {"default": Profile(**{**profs["stream"].__dict__, "name": "default"}),
                 **profs}
    profs["safe"] = Profile(name="safe", context=8192, mtp=0,
                            peer_gpu=profs["default"].peer_gpu,
                            offload=profs["default"].offload,
                            note="bring-up fallback: short context, no draft layer",
                            **common)
    return profs
