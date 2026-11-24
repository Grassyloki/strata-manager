# Strata Service Manager

A single-host control plane for [Strata](https://github.com/Niko1221/Strata)
inference servers: a curses TUI plus a CLI to check which GGUFs Strata can
load, re-quantise the ones it cannot, start and stop servers on dedicated ports
as an unprivileged user, and benchmark them.

Forked from the Unsloth Service Manager (`git log` keeps that history): the
TUI, host bars, port pool, state file and privilege drop are the same code.
What changed is everything Studio-specific — Strata has no presets database,
so launch settings are **profiles** in a TOML file per model, and the manager
owns the one decision that matters most for a big MoE on this box: **where the
experts go**.

Built for and tested on **2x Tesla V100-SXM2 32 GB (NVLink), 23 GB RAM**,
CachyOS, serving GGUFs out of Unsloth's Hugging Face cache without copying
them.

## Contents

- [What Strata is, and what it is not](#what-strata-is-and-what-it-is-not)
- [Expert tiers](#expert-tiers)
- [Layout on this box](#layout-on-this-box)
- [Usage](#usage)
- [Ornith-1.5-122B](#ornith-15-122b)
- [Profiles](#profiles)
- [Compatibility: which quants load](#compatibility-which-quants-load)
- [Re-quantising](#re-quantising)
- [Building the engine for Volta](#building-the-engine-for-volta)
- [The engine patch](#the-engine-patch)
- [Gotchas](#gotchas)
- [Tests](#tests)

| File | Purpose |
|------|---------|
| `strata_manager.py` | Entry point: TUI + CLI. |
| `strata_profiles.py` | Profiles (TOML) and the expert-tier planner. |
| `model_lib.py` | HF-cache + local-folder scanning, GGUF tensor tables, Strata compatibility. |
| `tui_lib.py` | Shared curses widgets (unchanged from the Unsloth manager). |
| `patches/strata-q36-expert-tiers.patch` | Engine patch: peer-GPU and file expert tiers. |
| `api_tester.sh` | whiptail client for any OpenAI-compatible endpoint (seeded with Strata's ports and key). |
| `tests/test_logic.py` | Unit tests for the planner, compatibility and scanning. |

Standard library only, Python 3.11+ (`tomllib`). Run as root.

## What Strata is, and what it is not

Strata is a model-specific engine, not a general GGUF runner. It has an engine
path for two architectures:

- `qwen4exp` — Qwen3.8-Flash-Next, served from Strata's own packs (its setup
  builds them). This manager lists such GGUFs but leaves them to `strata launch`.
- `qwen35moe` — the Qwen3.5/3.6 MoE family (Gated DeltaNet + gated attention,
  3:1), read **straight from the GGUF**. Qwen3.6-35B-A3B and **Ornith-1.5**
  (35B and 122B) are this architecture. This is what the manager runs.

On that path the routed experts must be in quant types the native expert
kernels were compiled for, checked separately for gate/up and down
([Compatibility](#compatibility-which-quants-load)). Unsloth's dynamic quants mix
types per layer, so a quant can look fine by name and still not load —
`check` says exactly why.

> The `strata` package installed on this box (`strata-bin`, `/usr/bin/strata`)
> is **an unrelated file manager** of the same name. paru picked it instead of
> `strata-engine-git`. Nothing here uses it; the engine is built from source
> (below). Remove it with `pacman -R strata-bin` if it was not wanted.

## Expert tiers

Strata keeps the busiest experts on the GPU and the rest further out. On the
`qwen35moe` path, upstream has two placements: every expert in VRAM, or a
**hybrid** mode — a fixed number of VRAM *slots* per layer that are
continually rebalanced toward the most-used experts (an expert cache), with the
CPU computing the misses. The catch: the hybrid mode keeps **every** expert in
pinned host RAM. A 47 GB Ornith quant on a 23 GB box cannot start.

`patches/strata-q36-expert-tiers.patch` adds two opt-in tiers, so the full
ladder is:

| Tier | Holds | Read by | Switch |
|---|---|---|---|
| 1. main GPU VRAM | dense weights, KV, buffers, and as many experts as fit | GPU0 kernels | — |
| 2. peer GPU VRAM | experts that do not fit GPU0 | GPU0 kernels **over NVLink**, in place | `STRATA_Q36_PEER_GPU=1` |
| 3. page cache (RAM) | hot experts outside VRAM | the CPU pool, the slot swaps | `STRATA_Q36_EXPERT_FILE=<path>` |
| 4. NVMe | cold experts | page faults into tier 3 | same |

Tier 2 turns two 32 GB cards into one 64 GB expert pool for a single model,
with no CPU in the decode path. Tiers 3–4 replace the pinned-RAM copy with a
file in the engine's layout (written once, reused while the GGUF is
unchanged), so the OS page cache becomes the RAM-level expert cache and
anything colder streams from the RAID0 NVMe. The VRAM slots in front of it
are still Strata's adaptive expert cache.

The profiles choose tiers; the manager sets the variables and
`CUDA_DEVICE_ORDER=PCI_BUS_ID` so GPU numbers mean the same card to
nvidia-smi and CUDA.

## Layout on this box

```
/mnt/stor1/strata/
  src/            Strata checkout (branch aibox-q36-tiers = upstream + the patch)
  llama.cpp/      llama.cpp at Strata's pinned commit (ggml for the build, gguf-py)
  build/strata    the engine, CUDA 12.9, sm_70
  venv/           system site-packages + regex (the server's one missing dependency)
  hf/             Strata's own HF cache (`download` writes here; Ornith Q8_0 + imatrix)
  models/         re-quantised GGUFs, listed as local/<Name>
  configs/        <model>/profiles.toml and the run-*.json written from them
  packs/          tokenizers unpacked from the GGUFs
  expert-cache/   expert files for the file tier
  logs/servers/   server + engine logs, benchmark JSON
  home/           the strata account's home
```

Unsloth's cache (`/mnt/stor1/unsloth_cache/huggingface`) is read in place.
Its top directory is mode 700, so the `strata` account has a **traverse-only
ACL** on it (`setfacl -m u:strata:x`): it can open the world-readable files
below but cannot list or change anything.

Ports **10101–10104** (the Unsloth manager owns 10001–10008).

## Usage

```bash
python strata_manager.py                    # TUI
python strata_manager.py doctor             # check the install
python strata_manager.py list               # every model + whether Strata loads it, and on which tiers
python strata_manager.py check <model>      # expert types per layer, sizes, plan at 32K-256K
python strata_manager.py profiles <model> [--init] [--edit]
python strata_manager.py start <model> [--profile peer] [--variant ST-IQ3X4] [--context 65536] [--dry-run]
python strata_manager.py status | test <model> | logs <model> [-f] [--engine]
python strata_manager.py benchmark <model> [--profile default --profile stream]
python strata_manager.py requant <model> [--layout ST-IQ3X4] [--dry-run]
python strata_manager.py download <repo> --include 'Q8_0/*'
python strata_manager.py stop <model> | stop-all | restart <model>
```

Model names match by suffix, as before (`start Ornith-1.5-122B`).

`start` prints the plan before anything loads — sizes, KV, which tier each
expert lands on, the env — then echoes the engine's own placement lines as it
loads. `--wait-gpu SECONDS` waits for other processes (Unsloth) to release the
cards; without it a busy card is refused, never taken.

**API key.** Strata serves without a key by default; this manager does not.
Every server gets `STRATA_MGR_API_KEY`, or a key minted once into
`/root/.strata-pids/api_key`, written into the 0600 run config (never the
command line). `status` shows its prefix. Clients use it as a normal bearer
token on `/v1` (OpenAI) or `/v1/messages` (Anthropic).

## Ornith-1.5-122B

`check unsloth/Ornith-1.5-122B-GGUF` explains why neither quant Unsloth
Studio uses loads: the UD-IQ3_XXS has IQ1_S gate/up and IQ2_S / IQ3_XXS / Q2_K
/ Q3_K downs; the UD-Q4_K_XL has Q4_K downs in 27 layers. Neither type is in
the engine's down-projection kernels.

So the manager builds its own from Unsloth's Q8_0 and imatrix:

```bash
python strata_manager.py download unsloth/Ornith-1.5-122B-GGUF --include 'Q8_0/*'
python strata_manager.py download unsloth/Ornith-1.5-122B-GGUF --include 'imatrix_unsloth.gguf_file'
python strata_manager.py requant unsloth/Ornith-1.5-122B-GGUF --layout ST-IQ3X4
python strata_manager.py profiles local/Ornith-1.5-122B --init
python strata_manager.py start local/Ornith-1.5-122B
```

`ST-IQ3X4` = gate/up IQ3_XXS, down IQ4_XS, everything else kept at Q8_0
(the MTP layer's experts IQ4_XS: the imatrix does not cover it):
47.9 GiB of experts + 6.3 GiB dense = 54.2 GiB. Its downs are a step *above*
the UD-IQ3_XXS's. Quantising took 36 min.

**Measured** (profile `default`, 32K context, MTP 2):

| | |
|---|---|
| placement | every expert in VRAM: 18.5 GiB on GPU0, 29.5 GiB on GPU1 (NVLink) |
| load | ~45 s |
| decode | **~41 tok/s** steady, TTFT 0.27 s |
| VRAM | ~30 GiB on each card |

Context is the tight part: KV is fp32 (52 KB/token) and lives on GPU0 with
the dense weights. 64K is ~1.7 GiB short of fitting every expert, so
`default` is 32K with the peer reserve at 512 MiB
(`env = {STRATA_Q36_PEER_RESERVE_MIB = "512"}`); for longer prompts use
`stream` (128K, ~92% of experts in VRAM, the rest streamed). The engine gives
back its packed Q8_0 decode copies (3.8 GiB) to make the experts fit — that
is upstream behaviour, now aware of the peer card.

The Q8_0 itself also loads (Q8_0 experts are supported): 117 GiB of experts,
so it runs as hybrid + file — ~half the experts cached in VRAM across both
cards, the rest streamed. Highest quality, much slower.

## Profiles

`<PROFILE_DIR>/<model>/profiles.toml`, one table per profile. Without a file
they are derived from the GGUF and the GPUs (`profiles <model>` shows them,
`--init` writes them out to edit):

```toml
[default]
note = "experts across both GPUs over NVLink, nothing on the CPU"
variant = "ST-IQ3X4"
context = 65536
mtp = 2                 # MTP draft tokens (0 = off)
parallel = 1            # requests decoded together (engine caps 8)
gpu = "0"               # main card, nvidia-smi number
peer_gpu = "1"          # "" = no peer tier
expert_file = false     # stream non-VRAM experts from a file
expert_vram_gib = 0.0   # main card's expert budget, 0 = engine auto
pool_workers = 0        # CPU expert threads, 0 = engine default
idle_unload_s = 0       # Strata unloads when idle this long
sampling = {temperature = 0.6, top_p = 0.95, top_k = 20}
```

Auto profiles: `default` (the fastest layout that fits), `peer`, `peer-long`
(the longest context the peer layout fits), `stream` (hybrid + file at 128K)
and `safe` (8K, no MTP). Sampling defaults to the model card's, read from the
GGUF's `general.sampling.*`. Unknown keys are an error, not ignored.

KV is fp32 on this path: **52 KB/token** for Ornith-122B (12 attention layers
+ MTP) — 3.3 GiB at 64K, 13 GiB at 256K, all on the main card. That, not the
experts, is what limits context in the peer layout.

## Compatibility: which quants load

From `src/kernels/cuda/iq_kernels.cu` (`STRATA_GU_FMTS` / `STRATA_D_FMTS`,
with `STRATA_Q6K_EXPERTS=ON`), mirrored in `model_lib.py`:

| | Takes |
|---|---|
| gate/up | IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS IQ1_M Q4_0 Q4_1 Q5_0 Q4_K Q5_K Q6_K Q8_0 (+ NVFP4, trellis) |
| down | IQ4_NL IQ4_XS Q4_0 Q4_1 Q5_0 Q5_1 Q5_K Q6_K Q8_0 (+ NVFP4, trellis) |

Not taken: **IQ1_S** anywhere; **Q2_K, Q3_K, Q4_K, IQ2_*, IQ3_*** as downs.
Plus the geometry guard: head 256, SSM state 128, conv 4, ≤512 experts,
≤15 active.

## Re-quantising

`requant` runs `llama-quantize --allow-requantize` with per-tensor overrides
on the experts only, the repo's imatrix if one is present, and the source's
own type as the base, so attention, shared experts, head and MTP keep their
precision. Output goes to `models/<Name>/<Name>-<layout>.gguf`.

| Layout | gate/up · down | ~bpw | For |
|---|---|---|---|
| `ST-IQ3X4` | IQ3_XXS · IQ4_XS | 3.5 | 122B in 2x32 GB VRAM |
| `ST-IQ4X` | IQ4_XS · IQ4_XS | 4.25 | just overflows 2x32 GB: hybrid |
| `ST-Q4K5` | Q4_K · Q5_K | 4.8 | VRAM cache + file streaming |
| `ST-Q5K6` | Q5_K · Q6_K | 5.8 | VRAM cache + file streaming |

`--dry-run` prints the per-tensor types and final size in about a minute.
A 122B takes ~45–60 min on this CPU. It runs as root (the quantizer is
Unsloth's build, which the service account cannot execute) and hands the file
to `strata`.

## Building the engine for Volta

CUDA 13 dropped sm_70 and must never replace `cuda-12.9` on this box. The
build uses 12.9 with gcc-14 as nvcc's host compiler:

```bash
cd /mnt/stor1/strata
export TMPDIR=$PWD/build-tmp PATH=/opt/cuda/bin:$PATH
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
  -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GGML_DIR=$PWD/llama.cpp
cmake --build build --target strata -j 8      # ~15 min; -j 8 because RAM is 23 GB
```

`llama.cpp` must be at the commit `LLAMA_CPP_COMMIT` in `src/setup.py`.
`strata-vision` (pictures) is not built yet; profiles are text-only.

Measured, Qwen3.6-35B-A3B UD-Q4_K_XL, greedy, 32-64K context:

| Placement | Decode |
|---|---:|
| every expert on GPU0 (stock or patched build) | ~101 tok/s |
| peer tier: GPU0 capped at 10 GiB, 8.8 GiB (47%) of experts on GPU1 over NVLink | ~85 tok/s |
| hybrid + file tier: 121 of 256 experts/layer in VRAM, rest on the CPU from the mapped file (CPU busy with a quantization) | 9-15 tok/s, rising as the cache warms |

## The engine patch

`patches/strata-q36-expert-tiers.patch`, applied on branch `aibox-q36-tiers`
of `src/`. About 200 lines in `src/qwen35/q36_engine.cu`, all in expert
placement; nothing changes unless one of its variables is set.

- **Peer tier.** Enables peer access to the second visible device, measures
  its free memory (less `STRATA_Q36_PEER_RESERVE_MIB`, default 1024), and
  allocates whole layers' expert blobs — or hybrid slots — there once the main
  card's budget is used. GPU0's kernels dereference them over NVLink. The
  all-in-VRAM test becomes `experts + one layer <= main budget + peer room`.
- **File tier.** In the hybrid mode, the host arena is a `MAP_SHARED`
  mapping of `STRATA_Q36_EXPERT_FILE` instead of `cudaHostAlloc`/`malloc`.
  Written once, `msync`ed, its pages dropped, then stamped
  (`<file>.stamp`: GGUF path, size, mtime, layout); a matching stamp skips
  the write next time. Linux only.

To re-apply after updating Strata:

```bash
cd /mnt/stor1/strata/src && git fetch && git rebase origin/main   # or: git apply ../../strata-manager/patches/...
```

## Gotchas

- **Unsloth shares the GPUs.** Studio loads models on demand and frees them
  after its idle TTL. `start` refuses a card another process holds; use
  `--wait-gpu 600` to wait it out. The manager never stops Unsloth's servers.
- **The engine is single-GPU upstream on this path.** Without the patch a
  second card does nothing for `qwen35moe`; `doctor` checks the binary.
- **Loads take a while.** A 54 GiB model is copied expert by expert into two
  cards; the first file-tier start also writes the expert file. The default
  readiness wait is 40 min.
- **Pinned RAM.** Never run the upstream hybrid mode (no file tier) with
  experts near total RAM: pinned memory cannot be swapped and the OOM killer
  picks a victim — possibly Unsloth's server.
- **`strata` the file manager** — see above.

## Tests

```bash
python3 -m unittest discover -s tests
```

Covers the tier planner, profile TOML round-trips and validation, the
compatibility rules (incl. the Q4_K-down case), GGUF table parsing, and
scanning: older snapshots, a repo split across two caches, the local folder.

## License

MIT, as the Unsloth manager.
