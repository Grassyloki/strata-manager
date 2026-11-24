"""
model_lib.py — Hugging Face cache and GGUF geometry for strata_manager.py.

Owns four things:

  1. Cache scanning: turn `models--org--repo` directories (in any number of
     HF caches -- Strata's own and Unsloth's, read-only) plus a plain local
     models folder into usable (repo_id, kind, GGUF variants, size) records.
  2. GGUF variant parsing and VRAM fit estimation for the local GPUs.
  3. Enough GGUF header parsing to read a model's native context length
     without loading it.
  4. Strata compatibility: the architecture and every expert tensor's quant
     type, checked against what the engine's kernels were compiled for, so a
     quant that cannot load is refused before a multi-minute launch.

How a model should be run -- the launch profiles -- lives in
strata_profiles.py instead.
"""
from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field

# =============================================================================
# HUGGING FACE CACHE
# =============================================================================

# Companion GGUFs that ship beside the weights but cannot be served on their
# own: vision projectors and multi-token-prediction / draft modules. Unsloth
# picks these up itself from the same directory, so listing them as loadable
# variants would only offer a launch that cannot work.
_NON_VARIANT_GGUF = re.compile(
    r"^(mmproj|mtp-|draft-)|-mmproj", re.IGNORECASE)

# A directory whose name is itself a quant tag: big repos ship one folder per
# quant with sharded files inside, and that folder name is what
# `--gguf-variant` expects.
_QUANT_DIR_RE = re.compile(
    r"^(?:UD-|ST-)?(?:IQ\d+[A-Z0-9_]*|Q\d+[A-Z0-9_]*|BF16|F16|F32)$",
    re.IGNORECASE)

# How deep to look for weights inside a snapshot. One level of nesting covers
# the quant-per-folder layout; deeper trees are collection repos, not models.
_SCAN_DEPTH = 2

# `Qwen3.6-27B-UD-Q4_K_XL.gguf` -> UD-Q4_K_XL
# `Ornith-1.5-122B-ST-IQ3X4.gguf` -> ST-IQ3X4   (this manager's own requants)
# `Model-Q8_0-00001-of-00003.gguf` -> Q8_0   (shards collapse to one variant)
_GGUF_VARIANT_RE = re.compile(
    r"-(?P<variant>"
    r"(?:UD-|ST-)?(?:IQ\d+[A-Z0-9_]*|Q\d+[A-Z0-9_]*|BF16|F16|F32)"
    r")"
    r"(?:-\d{5}-of-\d{5})?"
    r"\.gguf$",
    re.IGNORECASE,
)


@dataclass
class ModelInfo:
    repo_id: str                  # "unsloth/Qwen3.6-27B-MTP-GGUF"
    cache_dir: str                # .../hub/models--unsloth--Qwen3.6-27B-MTP-GGUF
    snapshot: str                 # resolved snapshot directory (may be "")
    kind: str = "hf"              # "gguf" or "hf"
    variants: dict[str, int] = field(default_factory=dict)  # variant -> bytes
    size_bytes: int = 0           # total on-disk size of the blobs
    source: str = ""              # which cache or folder it was found in
    # variant -> snapshot, for quants that came from a second cache holding
    # the same repo (see scan_all). Absent means `snapshot`.
    extra_snapshots: dict[str, str] = field(default_factory=dict)

    @property
    def is_gguf(self) -> bool:
        return self.kind == "gguf"

    @property
    def is_empty(self) -> bool:
        """No weights on disk — an aborted or not-yet-started download.

        The cache directory exists (HF creates it up front) but holds nothing
        servable, so this must be caught before a launch rather than after
        Unsloth fails to find a file.
        """
        return self.size_bytes == 0 and not self.variants

    def variant_names(self) -> list[str]:
        """Variants smallest-first, which is also roughly worst-to-best quality."""
        return sorted(self.variants, key=lambda v: (self.variants[v], v))


def hub_dir(hf_home: str) -> str:
    return os.path.join(hf_home, "hub")


def _resolve_snapshot(cache_dir: str) -> str:
    """Pick the snapshot a download actually points at.

    Prefer whatever `refs/main` names; fall back to the newest snapshot dir so a
    repo fetched by revision (no refs/main) is still usable.
    """
    snaps = os.path.join(cache_dir, "snapshots")
    if not os.path.isdir(snaps):
        return ""

    ref = os.path.join(cache_dir, "refs", "main")
    if os.path.isfile(ref):
        try:
            with open(ref) as f:
                rev = f.read().strip()
            cand = os.path.join(snaps, rev)
            if os.path.isdir(cand):
                return cand
        except OSError:
            pass

    try:
        entries = [os.path.join(snaps, d) for d in os.listdir(snaps)]
    except OSError:
        return ""
    dirs = [d for d in entries if os.path.isdir(d)]
    if not dirs:
        return ""
    return max(dirs, key=lambda d: os.stat(d).st_mtime)


def _real_size(path: str) -> int:
    """Size of a snapshot entry, following the symlink into blobs/."""
    try:
        return os.stat(path).st_size
    except OSError:
        return 0


def _iter_gguf(snapshot: str):
    """(relative dir, filename, absolute path) for GGUFs up to _SCAN_DEPTH."""
    for root, dirs, files in os.walk(snapshot):
        rel = os.path.relpath(root, snapshot)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth >= _SCAN_DEPTH:
            dirs[:] = []
        for name in files:
            if name.lower().endswith(".gguf"):
                yield ("" if rel == "." else rel, name,
                       os.path.join(root, name))


def _variant_of(reldir: str, name: str) -> str | None:
    """The variant a GGUF belongs to, or None for a companion file.

    The one naming rule for the whole module: `list` offers these names and
    the header lookups search by them, so two copies that drifted apart would
    leave a quant that lists fine but whose context reads as unknown.
    """
    # search, not match: the `-mmproj` alternative sits mid-name.
    if _NON_VARIANT_GGUF.search(name):
        return None
    if reldir and _QUANT_DIR_RE.match(os.path.basename(reldir)):
        # Quant-per-folder layout: the folder is the variant, and the
        # shards inside it all belong to that one variant.
        return os.path.basename(reldir)
    m = _GGUF_VARIANT_RE.search(name)
    # A single-file GGUF with an unrecognised tag still deserves to be
    # listed; name it after the file so it can at least be selected.
    variant = m.group("variant") if m else name[: -len(".gguf")]
    return f"{reldir}/{variant}" if reldir else variant


def _scan_snapshot(snapshot: str) -> tuple[str, dict[str, int]]:
    """Classify a snapshot as GGUF or HF-format and collect its variants.

    Sharded GGUFs are summed under one variant name, so `variants[v]` is the
    full weight size you need to fit, not the size of the first shard.
    """
    variants: dict[str, int] = {}
    saw_gguf = False

    for reldir, name, path in _iter_gguf(snapshot):
        saw_gguf = True
        variant = _variant_of(reldir, name)
        if variant is not None:
            variants[variant] = variants.get(variant, 0) + _real_size(path)

    return ("gguf" if saw_gguf else "hf"), variants


def _dir_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            total += _real_size(os.path.join(root, f))
    return total


def scan_models(hf_home: str) -> list[ModelInfo]:
    """Every model in the HF cache, sorted by repo id."""
    root = hub_dir(hf_home)
    if not os.path.isdir(root):
        return []

    out: list[ModelInfo] = []
    for entry in sorted(os.listdir(root)):
        if not entry.startswith("models--"):
            continue
        cache_dir = os.path.join(root, entry)
        if not os.path.isdir(cache_dir):
            continue

        repo_id = entry[len("models--"):].replace("--", "/")
        snapshot = _resolve_snapshot(cache_dir)
        kind, variants = _scan_snapshot(snapshot) if snapshot else ("hf", {})

        info = ModelInfo(
            repo_id=repo_id,
            cache_dir=cache_dir,
            snapshot=snapshot,
            kind=kind,
            variants=variants,
            size_bytes=_dir_size(os.path.join(cache_dir, "blobs")),
            source=hf_home,
        )
        # A quant fetched at an older revision stays in its own snapshot
        # after a newer download moves refs/main, and is just as servable:
        # offer it too, newest snapshot first on a name clash.
        snaps = os.path.join(cache_dir, "snapshots")
        try:
            others = sorted((os.path.join(snaps, d) for d in os.listdir(snaps)),
                            key=lambda d: os.stat(d).st_mtime, reverse=True)
        except OSError:
            others = []
        for snap in others:
            if snap == snapshot or not os.path.isdir(snap):
                continue
            k, vs = _scan_snapshot(snap)
            for v, size in vs.items():
                if v not in info.variants:
                    info.variants[v] = size
                    info.extra_snapshots[v] = snap
            if k == "gguf":
                info.kind = "gguf"
        out.append(info)
    return out


def scan_local(models_dir: str) -> list[ModelInfo]:
    """Models kept as plain folders of GGUFs (`<models_dir>/<Name>/*.gguf`).

    This is where the manager's own re-quantised files live. They are named
    `local/<Name>` so they can never collide with a Hugging Face repo id.
    """
    if not os.path.isdir(models_dir):
        return []
    out: list[ModelInfo] = []
    for entry in sorted(os.listdir(models_dir)):
        d = os.path.join(models_dir, entry)
        if not os.path.isdir(d) or entry.startswith("."):
            continue
        kind, variants = _scan_snapshot(d)
        if kind != "gguf":
            continue
        out.append(ModelInfo(repo_id=f"local/{entry}", cache_dir=d,
                             snapshot=d, kind=kind, variants=variants,
                             size_bytes=_dir_size(d), source=models_dir))
    return out


def scan_all(hf_homes: list[str], models_dir: str = "") -> list[ModelInfo]:
    """Every model in every cache, first cache winning on a duplicate repo id.

    A repo present in two caches (Strata downloaded a quant Unsloth already
    had) is listed once, from the first cache that holds it -- so put the
    cache whose copy should be served first.
    """
    seen: dict[str, ModelInfo] = {}
    for home in hf_homes:
        for m in scan_models(home):
            if m.repo_id not in seen:
                seen[m.repo_id] = m
            else:
                # Same repo, other cache: offer the union of their quants,
                # each still resolved from the cache that actually has it.
                base = seen[m.repo_id]
                for v, size in m.variants.items():
                    if v not in base.variants:
                        base.variants[v] = size
                        base.extra_snapshots[v] = m.extra_snapshots.get(v, m.snapshot)
    out = list(seen.values())
    if models_dir:
        out += scan_local(models_dir)
    return sorted(out, key=lambda m: m.repo_id.lower())


def match_model(models: list[ModelInfo], name: str) -> ModelInfo | None:
    """find_model over an already-scanned list."""
    for m in models:
        if m.repo_id == name:
            return m
    low = name.lower()
    hits = [m for m in models
            if m.repo_id.lower() == low or m.repo_id.split("/")[-1].lower() == low]
    if len(hits) == 1:
        return hits[0]
    hits = [m for m in models if low in m.repo_id.lower()]
    return hits[0] if len(hits) == 1 else None


def find_model(hf_home: str, name: str) -> ModelInfo | None:
    """Look a model up by exact repo id, then by unique case-insensitive suffix.

    The suffix match is what makes `start Qwen3.6-27B-MTP-GGUF` work without
    typing the org. Ambiguous shorthands deliberately return None rather than
    guessing which of two repos you meant.
    """
    models = scan_models(hf_home)
    for m in models:
        if m.repo_id == name:
            return m

    low = name.lower()
    hits = [m for m in models
            if m.repo_id.lower() == low or m.repo_id.split("/")[-1].lower() == low]
    if len(hits) == 1:
        return hits[0]

    hits = [m for m in models if low in m.repo_id.lower()]
    if len(hits) == 1:
        return hits[0]
    return None


def human_size(n: int) -> str:
    if n <= 0:
        return "-"
    size = float(n)
    for unit in ("B", "K", "M", "G", "T"):
        if size < 1024 or unit == "T":
            return (f"{size:.0f}{unit}" if unit in ("B", "K")
                    else f"{size:.1f}{unit}")
        size /= 1024.0
    return f"{size:.1f}T"


# =============================================================================
# SIZING
# =============================================================================

# llama.cpp needs headroom above the weights for the KV cache, compute buffers
# and CUDA context. 1.25x is the rule of thumb that has held on this box.
FIT_OVERHEAD = 1.25


def fits(variant_bytes: int, total_vram_gb: int) -> bool:
    if not variant_bytes:
        return True
    need_gb = (variant_bytes / (1024 ** 3)) * FIT_OVERHEAD
    return need_gb <= total_vram_gb


def fit_note(variant_bytes: int, per_gpu_gb: int, n_gpus: int) -> str:
    """One-word verdict on whether a variant can be served here."""
    if not variant_bytes:
        return ""
    weights_gb = variant_bytes / (1024 ** 3)
    need = weights_gb * FIT_OVERHEAD
    if need <= per_gpu_gb:
        return "fits 1 GPU"
    if need <= per_gpu_gb * n_gpus:
        return f"needs {n_gpus} GPUs"
    return "too large"


def suggest_variant(m: ModelInfo, per_gpu_gb: int, n_gpus: int) -> str:
    """Best-quality variant that still fits in total VRAM, else the smallest."""
    if not m.variants:
        return ""
    total = per_gpu_gb * n_gpus
    by_size = sorted(m.variants.items(), key=lambda kv: kv[1])
    ok = [name for name, size in by_size if fits(size, total)]
    return ok[-1] if ok else by_size[0][0]



# =============================================================================
# GGUF HEADER
# =============================================================================
# Just enough of the GGUF key/value block to read a model's native context
# length, which is what "max context" means before any VRAM capping. Unsloth
# reads the same key ({arch}.context_length) the same way; this is a local
# copy so a readout does not need a running server to answer the question.

_GGUF_MAGIC = 0x46554747          # b"GGUF" as a little-endian u32

# Byte width of every fixed-size GGUF value type. Strings (8) and arrays (9)
# are variable and handled inline.
_GGUF_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
               10: 8, 11: 8, 12: 8}


def _gguf_skip(f, vtype: int) -> bool:
    """Advance past one value. False means the type is unknown or the file is
    malformed, at which point the caller must stop rather than resync onto
    whatever bytes come next."""
    if vtype == 8:                                     # STRING
        raw = f.read(8)
        if len(raw) < 8:
            return False
        n = struct.unpack("<Q", raw)[0]
        if n > 1 << 30:
            return False
        f.seek(n, 1)
        return True
    if vtype == 9:                                     # ARRAY
        head = f.read(12)
        if len(head) < 12:
            return False
        atype, alen = struct.unpack("<IQ", head)
        if alen > 1 << 30:
            return False
        if atype == 8:
            for _ in range(alen):
                raw = f.read(8)
                if len(raw) < 8:
                    return False
                f.seek(struct.unpack("<Q", raw)[0], 1)
            return True
        if atype not in _GGUF_FIXED:
            return False
        f.seek(_GGUF_FIXED[atype] * alen, 1)
        return True
    if vtype in _GGUF_FIXED:
        f.seek(_GGUF_FIXED[vtype], 1)
        return True
    return False


def gguf_native_context(path: str) -> int | None:
    """`{arch}.context_length` from a GGUF header, or None.

    The architecture is learned from general.architecture, which GGUF writes
    before the arch-namespaced keys, so one forward pass is enough. Returns
    None for a non-GGUF, an unreadable file, or a zero/absent value — a real
    context length is positive, and treating garbage as a length would publish
    a window no fitter ever agreed to.
    """
    arch = None
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            if len(head) < 24:
                return None
            magic, _version, _tensors, kv_count = struct.unpack("<IIQQ", head)
            if magic != _GGUF_MAGIC:
                return None
            for _ in range(kv_count):
                raw = f.read(8)
                if len(raw) < 8:
                    return None
                klen = struct.unpack("<Q", raw)[0]
                if klen > 1 << 20:
                    return None
                key = f.read(klen).decode("utf-8", "replace")
                raw = f.read(4)
                if len(raw) < 4:
                    return None
                vtype = struct.unpack("<I", raw)[0]

                if vtype == 8 and key == "general.architecture":
                    n = struct.unpack("<Q", f.read(8))[0]
                    if n > 1 << 22:
                        return None
                    arch = f.read(n).decode("utf-8", "replace")
                elif (arch and vtype in (4, 10)
                      and key == f"{arch}.context_length"):
                    width = 4 if vtype == 4 else 8
                    val = struct.unpack("<I" if vtype == 4 else "<Q",
                                        f.read(width))[0]
                    return val if val > 0 else None
                elif not _gguf_skip(f, vtype):
                    return None
    except (OSError, struct.error, UnicodeDecodeError):
        return None
    return None


def variant_gguf_path(m: ModelInfo, variant: str) -> str:
    """A file belonging to `variant`, for header reads. Any shard will do —
    every shard of one model carries the same architecture metadata."""
    files = variant_files(m, variant)
    return files[0] if files else ""


def variant_files(m: ModelInfo, variant: str) -> list[str]:
    """Every GGUF of `variant`, shards in order. The first is the one to hand
    an engine: a split GGUF is opened through its first shard."""
    snap = m.extra_snapshots.get(variant, m.snapshot)
    if not snap or not variant:
        return []
    return sorted(path for reldir, name, path in _iter_gguf(snap)
                  if _variant_of(reldir, name) == variant)


def native_context(m: ModelInfo, variant: str = "") -> int | None:
    """Native context of a cached model, from whichever GGUF is servable."""
    if not m.is_gguf:
        return None
    path = variant_gguf_path(m, variant) if variant else ""
    if not path:
        for name in m.variant_names():
            path = variant_gguf_path(m, name)
            if path:
                break
    return gguf_native_context(path) if path else None


_MMPROJ_RE = re.compile(r"^mmproj|-mmproj", re.IGNORECASE)


def has_mmproj(m: ModelInfo) -> bool:
    """Whether the snapshot ships a vision projector Unsloth would attach.

    What "vision on" means depends on this: with no projector on disk the
    switch has nothing to attach, so on and off are the same server.
    """
    return bool(mmproj_path(m))


def mmproj_path(m: ModelInfo) -> str:
    """The snapshot's vision projector, preferring F16 (what Strata pins)."""
    if not m.is_gguf or not m.snapshot:
        return ""
    found = sorted((p for _d, name, p in _iter_gguf(m.snapshot)
                    if _MMPROJ_RE.search(name)),
                   key=lambda p: ("F16" not in os.path.basename(p), p))
    return found[0] if found else ""


# =============================================================================
# STRATA COMPATIBILITY
# =============================================================================
# Strata is not a general GGUF runner. Its engine has a path for exactly two
# architectures, and on the Qwen3.6 path (qwen35moe) every routed expert must
# be in a quant type the native expert kernels were compiled for -- checked
# per layer, separately for gate/up and for down. Unsloth's dynamic quants mix
# types layer by layer, so a file can be "Q4" by name and still carry a layer
# the engine refuses. Reading the tensor table (a few MB at the start of each
# shard) answers that in a second instead of after a minutes-long load.

# ggml type ids -> names, for messages. Strata's own ids (40 NVFP4, 144-146
# trellis) are included so its packs read sensibly too.
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
    35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 42: "type42",
    144: "TRELLIS2", 145: "TRELLIS3", 146: "TRELLIS4",
}
GGML_IDS = {v: k for k, v in GGML_TYPES.items()}

# What the engine's expert kernels take, as compiled into this box's build
# (src/kernels/cuda/iq_kernels.cu: STRATA_GU_FMTS / STRATA_D_FMTS with
# STRATA_Q6K_EXPERTS=ON, the CMake default). Keep in step with the engine.
STRATA_GU_TYPES = frozenset({16, 17, 18, 21, 22, 23, 29, 42, 12, 13, 14, 6, 2,
                             3, 8, 40, 144, 145})
STRATA_D_TYPES = frozenset({20, 23, 42, 7, 6, 2, 3, 8, 13, 14, 40, 144, 146})

# Architectures with an engine path. qwen4exp (Qwen3.8-Flash-Next) is served
# from Strata's own packs, which its setup builds; this manager runs the
# GGUF-in-place family.
STRATA_ARCHES = {"qwen35moe": "Qwen3.6 path", "qwen4exp": "Flash-Next path"}


@dataclass
class GgufTable:
    """One model's metadata and tensor table, merged over its shards."""
    arch: str = ""
    meta: dict = field(default_factory=dict)     # scalar keys only
    tensors: dict[str, tuple[int, int]] = field(default_factory=dict)  # name -> (type, bytes)

    def num(self, key: str, default=None):
        v = self.meta.get(f"{self.arch}.{key}", default)
        return v if isinstance(v, (int, float)) else default

    def expert_bytes(self) -> int:
        return sum(b for n, (_t, b) in self.tensors.items() if "_exps." in n)

    def dense_bytes(self) -> int:
        return sum(b for n, (_t, b) in self.tensors.items() if "_exps." not in n)


def _gguf_read_value(f, vtype: int):
    """One scalar value, or a skipped composite (returns None)."""
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}.get(vtype)
    if fmt:
        size = struct.calcsize(fmt)
        raw = f.read(size)
        if len(raw) < size:
            raise struct.error("short read")
        return struct.unpack(fmt, raw)[0]
    if vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 1 << 24:
            raise struct.error("string too long")
        return f.read(n).decode("utf-8", "replace")
    if not _gguf_skip(f, vtype):
        raise struct.error(f"unknown value type {vtype}")
    return None


def gguf_table(paths: list[str]) -> GgufTable | None:
    """The merged metadata and tensor table of a (possibly split) GGUF.

    Tensor byte sizes come from the gaps between data offsets, so they are
    right for every type, including ones this module has no block size for.
    None if any shard is unreadable or not a GGUF.
    """
    tab = GgufTable()
    for path in paths:
        try:
            fsize = os.path.getsize(path)
            with open(path, "rb") as f:
                magic, _ver, n_tensors, n_kv = struct.unpack("<IIQQ", f.read(24))
                if magic != _GGUF_MAGIC:
                    return None
                align = 32
                for _ in range(n_kv):
                    klen = struct.unpack("<Q", f.read(8))[0]
                    if klen > 1 << 20:
                        return None
                    key = f.read(klen).decode("utf-8", "replace")
                    vtype = struct.unpack("<I", f.read(4))[0]
                    val = _gguf_read_value(f, vtype)
                    if val is None:
                        continue
                    if key == "general.alignment" and isinstance(val, int):
                        align = val or 32
                    tab.meta.setdefault(key, val)
                infos = []
                for _ in range(n_tensors):
                    nlen = struct.unpack("<Q", f.read(8))[0]
                    name = f.read(nlen).decode("utf-8", "replace")
                    ndim = struct.unpack("<I", f.read(4))[0]
                    f.seek(8 * ndim, 1)
                    ttype, off = struct.unpack("<IQ", f.read(12))
                    infos.append((off, name, ttype))
                data_start = (f.tell() + align - 1) // align * align
        except (OSError, struct.error, UnicodeDecodeError, ValueError):
            return None
        infos.sort()
        for i, (off, name, ttype) in enumerate(infos):
            end = infos[i + 1][0] if i + 1 < len(infos) else fsize - data_start
            tab.tensors[name] = (ttype, max(0, end - off))
    tab.arch = str(tab.meta.get("general.architecture", ""))
    return tab


def type_name(t: int) -> str:
    return GGML_TYPES.get(t, f"type{t}")


@dataclass
class Compat:
    ok: bool
    arch: str
    problems: list[str]
    # (gate/up type, down type) -> layer count, for the report
    pairs: dict[tuple[str, str], int] = field(default_factory=dict)
    expert_bytes: int = 0
    dense_bytes: int = 0
    layers: int = 0


def strata_compat(tab: GgufTable) -> Compat:
    """Whether Strata's GGUF-in-place engine path can load this model."""
    problems: list[str] = []
    pairs: dict[tuple[str, str], int] = {}
    if tab.arch not in STRATA_ARCHES:
        return Compat(False, tab.arch,
                      [f"architecture '{tab.arch or '?'}' has no Strata engine "
                       f"path (only {', '.join(STRATA_ARCHES)})"])
    if tab.arch == "qwen4exp":
        return Compat(False, tab.arch,
                      ["Qwen3.8-Flash-Next is served from Strata's own packs: "
                       "use Strata's setup (strata launch) for it"])

    # The geometry the Qwen3.6 path's kernels take (q36_engine.cu:place/load).
    for key, want in (("attention.key_length", 256), ("ssm.state_size", 128),
                      ("ssm.conv_kernel", 4)):
        got = tab.num(key)
        if got is not None and got != want:
            problems.append(f"{tab.arch}.{key} = {got}, the kernels take {want}")
    if (tab.num("expert_count") or 0) > 512:
        problems.append("more than 512 experts")
    if (tab.num("expert_used_count") or 0) > 15:
        problems.append("more than 15 experts per token")
    if (tab.num("embedding_length") or 0) % 256:
        problems.append("embedding width is not a multiple of 256")

    layers = 0
    i = 0
    while f"blk.{i}.ffn_gate_exps.weight" in tab.tensors:
        g = tab.tensors[f"blk.{i}.ffn_gate_exps.weight"][0]
        u = tab.tensors.get(f"blk.{i}.ffn_up_exps.weight", (g, 0))[0]
        d = tab.tensors.get(f"blk.{i}.ffn_down_exps.weight", (-1, 0))[0]
        pair = (type_name(g), type_name(d))
        pairs[pair] = pairs.get(pair, 0) + 1
        if g != u:
            problems.append(f"layer {i}: gate {type_name(g)} and up "
                            f"{type_name(u)} differ")
        if g not in STRATA_GU_TYPES:
            problems.append(f"layer {i}: gate/up {type_name(g)} is not a type "
                            "the expert kernels take")
        if d not in STRATA_D_TYPES:
            problems.append(f"layer {i}: down {type_name(d)} is not a type "
                            "the expert kernels take")
        layers += 1
        i += 1
    if not layers:
        problems.append("no routed expert tensors found")
    return Compat(not problems, tab.arch, problems, pairs,
                  tab.expert_bytes(), tab.dense_bytes(), layers)


def summarize_problems(problems: list[str], limit: int = 4) -> list[str]:
    """Collapse per-layer complaints of one kind into one line each."""
    kinds: dict[str, list[str]] = {}
    other: list[str] = []
    for p in problems:
        m = re.match(r"layer (\d+): (.*)", p)
        if m:
            kinds.setdefault(m.group(2), []).append(m.group(1))
        else:
            other.append(p)
    out = other + [f"{what} ({len(ls)} layer{'s' if len(ls) != 1 else ''}: "
                   f"{','.join(ls[:6])}{'…' if len(ls) > 6 else ''})"
                   for what, ls in kinds.items()]
    return out[:limit] + ([f"… and {len(out) - limit} more"] if len(out) > limit else [])
