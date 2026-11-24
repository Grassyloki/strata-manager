#!/usr/bin/env python3
"""
strata_manager.py — control plane for Strata inference servers.

Forked from unsloth_manager.py: the same TUI, host bars, port pool, state
file and privilege drop, with Unsloth Studio swapped out for Strata
(github.com/Niko1221/Strata) -- an engine that runs big MoE models from a GGUF
by keeping the hot experts on the GPU and the rest further out.

Runs as root, serves as the `strata` user. Each launch is a
(model, variant, profile, port) tuple: Strata's API server is started over its
engine with a run config written from the profile, dropped to the strata user,
and tracked in a state file so several models can be served at once.

    python strata_manager.py                          # interactive TUI
    python strata_manager.py list                     # models + Strata compatibility
    python strata_manager.py check <model>            # why a quant does / does not load, and the tier plan
    python strata_manager.py start <model> --profile peer
    python strata_manager.py requant <model>          # make a Strata-compatible quant from Q8_0/BF16
    python strata_manager.py status

Models are read from Strata's own Hugging Face cache, from Unsloth's (read
only -- nothing is copied), and from a local folder of re-quantised GGUFs.

Where the experts go -- one GPU, two GPUs over NVLink, or VRAM as a cache in
front of a file streamed through the page cache -- is the profile's choice;
see strata_profiles.py and patches/strata-q36-expert-tiers.patch.
"""
from __future__ import annotations

import argparse
import datetime
import grp
import json
import os
import pwd
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import NoReturn

import model_lib as ml
import strata_profiles as sp
import tui_lib as tui

# =============================================================================
# CONFIG
# =============================================================================

# Settings come from the environment. A checkout is meant to be usable as-is,
# so nothing host-specific is baked in here: an optional `local.env` beside
# this script supplies the values for one machine without being committed.
#
# Precedence is the usual one -- a real environment variable beats the file --
# so a systemd unit or a one-off `STRATA_MGR_... = ...` on the command line
# still wins.
ENV_FILE = os.environ.get("STRATA_MGR_ENV_FILE") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "local.env")


def _load_env_file(path: str) -> None:
    try:
        with open(path) as f:
            lines = f.readlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ").strip()
        key, sep, val = line.partition("=")
        key = key.strip()
        # Only our own namespace: a config file has no business setting PATH.
        if not sep or not key.startswith("STRATA_MGR_"):
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        os.environ.setdefault(key, val)


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)



_load_env_file(ENV_FILE)


# The account the servers run as. Never root: the engine parses untrusted
# GGUFs and the server is a network service.
RUN_USER = _env("STRATA_MGR_USER", "strata")

# Everything Strata needs lives under one root: the source checkout (server
# and tools), the engine build, the venv, and the manager's working folders.
STRATA_ROOT = _env("STRATA_MGR_ROOT", "/mnt/stor1/strata")
STRATA_SRC = _env("STRATA_MGR_SRC", os.path.join(STRATA_ROOT, "src"))
STRATA_ENGINE = _env("STRATA_MGR_ENGINE", os.path.join(STRATA_ROOT, "build", "strata"))
STRATA_VISION = _env("STRATA_MGR_VISION", os.path.join(STRATA_ROOT, "build-vision", "bin", "strata-vision"))
STRATA_PYTHON = _env("STRATA_MGR_PYTHON", os.path.join(STRATA_ROOT, "venv", "bin", "python"))
GGUF_PY = _env("STRATA_MGR_GGUF_PY", os.path.join(STRATA_ROOT, "llama.cpp", "gguf-py"))
RUN_HOME = _env("STRATA_MGR_RUN_HOME", os.path.join(STRATA_ROOT, "home"))

# Model sources, searched in order: Strata's own HF cache first (what
# `download` writes), then Unsloth's, read-only. A repo in both is listed once.
HF_HOMES = [p for p in _env(
    "STRATA_MGR_HF_HOMES",
    f"{os.path.join(STRATA_ROOT, 'hf')}:/mnt/stor1/unsloth_cache/huggingface",
).split(":") if p]
DOWNLOAD_HF_HOME = HF_HOMES[0] if HF_HOMES else os.path.join(STRATA_ROOT, "hf")
MODELS_DIR = _env("STRATA_MGR_MODELS_DIR", os.path.join(STRATA_ROOT, "models"))

# The manager's own folders, all owned by RUN_USER.
PROFILE_DIR = _env("STRATA_MGR_PROFILE_DIR", os.path.join(STRATA_ROOT, "configs"))
PACK_DIR = _env("STRATA_MGR_PACK_DIR", os.path.join(STRATA_ROOT, "packs"))
EXPERT_CACHE_DIR = _env("STRATA_MGR_EXPERT_CACHE_DIR", os.path.join(STRATA_ROOT, "expert-cache"))

STATE_DIR = _env("STRATA_MGR_STATE_DIR", "/root/.strata-pids")
STATE_FILE = os.path.join(STATE_DIR, "state.json")
KEY_FILE = os.path.join(STATE_DIR, "api_key")
# Under the Strata root, not /root: the engine (as RUN_USER) writes its log here.
LOG_DIR = _env("STRATA_MGR_LOG_DIR", os.path.join(STRATA_ROOT, "logs", "servers"))

# The API port pool. Kept clear of the Unsloth manager's 10001-10008 so both
# can run side by side on one box.
BASE_PORT = int(_env("STRATA_MGR_BASE_PORT", "10101"))
MAX_INSTANCES = int(_env("STRATA_MGR_MAX_INSTANCES", "4"))
if MAX_INSTANCES < 1:
    raise SystemExit("STRATA_MGR_MAX_INSTANCES must be at least 1")
PORT_POOL = range(BASE_PORT, BASE_PORT + MAX_INSTANCES)
PORT_POOL_LABEL = (f"{PORT_POOL.start}-{PORT_POOL[-1]}" if MAX_INSTANCES > 1
                   else str(PORT_POOL.start))
BIND_HOST = _env("STRATA_MGR_BIND_HOST", "0.0.0.0")
PUBLIC_HOST = _env("STRATA_MGR_PUBLIC_HOST", "") or socket.gethostname()
PUBLIC_SCHEME = _env("STRATA_MGR_PUBLIC_SCHEME", "http")

# Strata recommends a key on a network but never requires one. This manager
# does require one off loopback: STRATA_MGR_API_KEY if set, else a key minted
# once into STATE_DIR/api_key. "none" serves without a key, deliberately.
API_KEY = _env("STRATA_MGR_API_KEY", "")
HF_TOKEN = _env("STRATA_MGR_HF_TOKEN", "")

QUANTIZE_BIN = _env("STRATA_MGR_QUANTIZE_BIN",
                    "/mnt/stor1/unsloth/llama.cpp/build/bin/llama-quantize")

STOP_TIMEOUT_SEC = int(_env("STRATA_MGR_STOP_TIMEOUT", "30"))
# A 120B model writes its expert file on first start and copies ~50 GB into
# VRAM on every start, so the default wait is long.
LOAD_TIMEOUT_SEC = int(_env("STRATA_MGR_LOAD_TIMEOUT", "2400"))
LOG_KEEP = int(_env("STRATA_MGR_LOG_KEEP", "3"))

TEST_PROMPT = "Briefly explain what a buffer overflow is."
BENCH_PROMPT = (
    "Write a detailed technical explanation of how TCP congestion control "
    "works, covering slow start, congestion avoidance, fast retransmit and "
    "fast recovery. Aim for at least 500 words."
)
BENCH_WARMUP = 1
BENCH_RUNS = 3
BENCH_MAX_TOKENS = 400
BENCH_WINDOW = 5.0
OFFLOAD_SILENCE_S = 1800
BENCH_FREEZE_TIMEOUT = 300   # the hybrid mode's first tokens can wait on the drive

STEADY_MIN_TOKENS = 16
STEADY_MIN_SPAN = 0.25

# The fixed PATH the servers get, not root's.
CHILD_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

_C_GREEN, _C_YELLOW = tui.C_GREEN, tui.C_YELLOW
_C_DIM, _C_CYAN = tui.C_DIM, tui.C_CYAN
_C_RED = tui.C_RED

_gpu_cache: list[dict] = []


# =============================================================================
# SMALL HELPERS
# =============================================================================
def _die(msg: str, code: int = 1) -> NoReturn:
    print(f"  Error: {msg}")
    sys.exit(code)


def _safe_name(repo_id: str) -> str:
    """Filesystem-safe form of a repo id, for log file names."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", repo_id)


def _rotate_log(path: str):
    """Keep the last LOG_KEEP launches so a crash loop stays diagnosable."""
    if not os.path.exists(path):
        return
    for i in range(LOG_KEEP - 1, 0, -1):
        older, newer = f"{path}.{i}", f"{path}.{i - 1}" if i > 1 else path
        if os.path.exists(newer):
            try:
                os.replace(newer, older)
            except OSError:
                pass


def _has_command(name: str) -> bool:
    return shutil.which(name) is not None


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


def _pid_alive(pid: int) -> bool:
    """True if the process exists and has not exited.

    A zombie answers kill(0) successfully, so the signal probe alone reports a
    server we just killed as still running whenever the manager is its parent
    (start and stop in one process, e.g. benchmark). Check the state field too.
    """
    if pid < 2:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True

    try:
        with open(f"/proc/{pid}/stat") as f:
            data = f.read()
        # The comm field is parenthesised and may itself contain spaces, so
        # state is the first field after the final ')'.
        state = data[data.rfind(")") + 1:].split()[0]
        return state != "Z"
    except (OSError, IndexError):
        return True


def _reap_children():
    """Clear zombies left by servers this process started and then killed."""
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except OSError:
        pass


def _fmt_uptime(started: float) -> str:
    secs = max(0, int(time.time() - started))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _load_state() -> dict:
    if not os.path.isfile(STATE_FILE):
        return {"models": {}}
    try:
        with open(STATE_FILE) as f:
            state = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"models": {}}
    state.setdefault("models", {})
    return state


def _save_state(state: dict):
    _ensure_dirs()
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)


def _prune_dead(state: dict) -> tuple[dict, list[str]]:
    """Drop entries whose process is gone, so `status` never lies."""
    dead = [name for name, e in state["models"].items()
            if not _pid_alive(int(e.get("pid", 0)))]
    for name in dead:
        state["models"].pop(name, None)
    if dead:
        _save_state(state)
    return state, dead


def _get_running() -> dict:
    state, _ = _prune_dead(_load_state())
    return state["models"]


def _next_port(state: dict) -> int:
    """The lowest free port in the pool.

    Never walks past the pool: the pool is the whole contract with clients, and
    a server quietly bound outside it would be one nothing knows to look for.
    """
    taken = {int(e["port"]) for e in state["models"].values()}
    for port in PORT_POOL:
        if port not in taken and _port_free(port):
            return port
    # Distinguish "the manager is full" from "something else took the ports",
    # because the fix is completely different.
    blocked = [p for p in PORT_POOL if p not in taken and not _port_free(p)]
    if blocked:
        _die(f"no free port in {PORT_POOL_LABEL}: "
             f"{len(taken)} in use by this manager, and "
             f"{', '.join(str(p) for p in blocked)} "
             f"{'is' if len(blocked) == 1 else 'are'} held by another process.")
    _die(f"all {MAX_INSTANCES} instance slots are in use "
         f"(ports {PORT_POOL_LABEL}). Stop a server first, or raise "
         f"STRATA_MGR_MAX_INSTANCES.")


def _smi_num(s: str) -> float | None:
    """A numeric nvidia-smi field, or None for "[N/A]" / "[Not Supported]"."""
    try:
        return float(s)
    except ValueError:
        return None


def _query_gpus(timeout: float = 6.0) -> list[dict]:
    if not _has_command("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.total,memory.used,"
             "utilization.gpu,temperature.gpu,power.draw,power.limit",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout).stdout
    except (subprocess.SubprocessError, OSError):
        return []

    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "total_mb": int(parts[2]),
                "used_mb": int(parts[3]),
                # Live sensors; any of them may be unsupported on a given card.
                "util_pct": _smi_num(parts[4]),
                "temp_c": _smi_num(parts[5]),
                "power_w": _smi_num(parts[6]),
                "power_limit_w": _smi_num(parts[7]),
            })
        except ValueError:
            continue
    return gpus


def _gpus(refresh: bool = False) -> list[dict]:
    global _gpu_cache
    if refresh or not _gpu_cache:
        _gpu_cache = _query_gpus()
    return _gpu_cache


def _n_gpus() -> int:
    return len(_gpus()) or 1


def _managed_pids() -> set[int]:
    """Every server pid this manager owns, and all their descendants.

    Strata's server starts its engine in a session of its own, so the engine
    -- the process actually holding the VRAM -- shares no process group with
    the server we launched. Walking parent links finds it anyway."""
    roots = set()
    for e in _get_running().values():
        pid = int(e.get("pid", 0))
        if pid:
            roots.add(pid)
    if not roots:
        return roots
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                ppid = int(f.read().rpartition(")")[2].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(entry))
    pids, todo = set(), list(roots)
    while todo:
        pid = todo.pop()
        if pid not in pids:
            pids.add(pid)
            todo.extend(children.get(pid, []))
    return pids


def _gpu_usage_split(timeout: float = 6.0,
                     pids: set[int] | None = None) -> list[dict]:
    """Per-GPU memory split into 'ours' vs 'other', for the TUI bars.

    nvidia-smi reports compute-apps per GPU; anything whose pid sits in a
    process group we launched counts as ours. `pids` narrows "ours" to those
    servers alone, for attributing memory to one of several.
    """
    gpus = _gpus(refresh=True)
    if not gpus:
        return []

    ours = set(pids) if pids is not None else _managed_pids()
    our_pgids = set()
    for pid in ours:
        try:
            our_pgids.add(os.getpgid(pid))
        except (ProcessLookupError, PermissionError):
            pass

    per_gpu_ours = {g["index"]: 0 for g in gpus}
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-compute-apps=gpu_uuid,pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout).stdout
        uuid_out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout).stdout
    except (subprocess.SubprocessError, OSError):
        out = uuid_out = ""

    uuid_to_index = {}
    for line in uuid_out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            try:
                uuid_to_index[parts[1]] = int(parts[0])
            except ValueError:
                pass

    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        idx = uuid_to_index.get(parts[0])
        if idx is None:
            continue
        try:
            pid, mb = int(parts[1]), int(parts[2])
        except ValueError:
            continue
        mine = pid in ours
        if not mine:
            try:
                mine = os.getpgid(pid) in our_pgids
            except (ProcessLookupError, PermissionError):
                mine = False
        if mine:
            per_gpu_ours[idx] = per_gpu_ours.get(idx, 0) + mb

    split = []
    for g in gpus:
        mine = min(per_gpu_ours.get(g["index"], 0), g["used_mb"])
        split.append({
            **g,
            "ours_mb": mine,
            "other_mb": max(0, g["used_mb"] - mine),
        })
    return split


def _read_kb_fields(path: str) -> dict[str, int]:
    """`Key:   123 kB` lines -- /proc/meminfo and /proc/<pid>/status -- as
    {key: kB}. Lines whose value is not a number are skipped."""
    out = {}
    with open(path) as f:
        for line in f:
            k, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                out[k] = int(parts[0])
    return out


_CPU_HWMON = ("k10temp", "zenpower", "coretemp", "cpu_thermal", "soc_thermal")


def _cpu_temp_c(root: str = "/sys/class/hwmon") -> float | None:
    """The hottest CPU package, in °C, or None if no sensor says.

    One reading per chip, so a two-die Threadripper or a two-socket Xeon
    reports its hotter half. On AMD, Tdie wins over Tctl where both exist:
    first- and second-generation Threadripper add a fixed 27°C to Tctl for
    fan control, and Tdie is the real die. Intel's is "Package id N".
    """
    best = None
    try:
        chips = os.listdir(root)
    except OSError:
        return None
    for chip in chips:
        d = os.path.join(root, chip)
        try:
            with open(os.path.join(d, "name")) as f:
                if f.read().strip() not in _CPU_HWMON:
                    continue
            names = os.listdir(d)
        except OSError:
            continue
        temps = {}
        for n in names:
            if not (n.startswith("temp") and n.endswith("_input")):
                continue
            try:
                with open(os.path.join(d, n)) as f:
                    c = int(f.read().strip()) / 1000
            except (OSError, ValueError):
                continue
            try:
                with open(os.path.join(d, n[:-6] + "_label")) as f:
                    label = f.read().strip()
            except OSError:
                label = n
            temps[label] = c
        if not temps:
            continue
        pkg = [c for k, c in temps.items() if k.startswith("Package id")]
        c = (temps.get("Tdie") or temps.get("Tctl")
             or (max(pkg) if pkg else max(temps.values())))
        best = c if best is None else max(best, c)
    return best


_CPU_NAME: str | None = None


def _cpu_name() -> str:
    """The CPU's model, without the trademark and core-count noise."""
    global _CPU_NAME
    if _CPU_NAME is None:
        name = ""
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        name = line.partition(":")[2]
                        break
        except OSError:
            pass
        name = re.sub(r"\((R|TM|tm)\)|\bCPU\b|\bProcessor\b|\d+-Core|@.*",
                      "", name)
        _CPU_NAME = " ".join(name.split())
    return _CPU_NAME


def _cpu_sample(uid: int, pgids: set[int]) -> dict:
    """One snapshot of CPU time, and of what our processes hold in memory.

    `procs` maps each pid running as `uid`, or sitting in one of `pgids`, to
    (cpu ticks, start tick, RSS kB, swap kB). RSS here is anonymous plus
    shared memory: llama-server's mmapped weights are page cache, which
    MemAvailable already counts as free, so including them would credit
    strata with memory the kernel can take back.
    """
    with open("/proc/stat") as f:
        vals = [int(v) for v in f.readline().split()[1:]]
    # user nice system idle iowait irq softirq steal; guest time is already
    # inside user and nice.
    total = sum(vals[:8])
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    with open("/proc/uptime") as f:
        at = float(f.read().split()[0]) * _CLK_TCK

    procs = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            if (os.stat(f"/proc/{entry}").st_uid != uid
                    and os.getpgid(pid) not in pgids):
                continue
            with open(f"/proc/{entry}/stat") as f:
                # comm is in parentheses and may hold spaces or ")".
                fields = f.read().rpartition(")")[2].split()
            status = _read_kb_fields(f"/proc/{entry}/status")
        except (OSError, ValueError):
            continue
        try:
            ticks, start = int(fields[11]) + int(fields[12]), int(fields[19])
        except (IndexError, ValueError):
            continue
        rss = status.get("RssAnon", 0) + status.get("RssShmem", 0)
        procs[pid] = (ticks, start, rss, status.get("VmSwap", 0))
    return {"busy": total - idle, "total": total, "at": at, "procs": procs}


def _cpu_split(prev: dict, cur: dict) -> tuple[float, float] | None:
    """(busy %, ours %) of the whole machine between two _cpu_sample()s.

    A process present in both is charged what it used in between; one that
    started since `prev` is charged everything it has used, and one that
    merely became ours (a pid that was always there) is charged nothing,
    because its earlier time predates the window. A recycled pid is told
    apart by its start tick.
    """
    span = cur["total"] - prev["total"]
    if span <= 0:
        return None
    ours = 0
    for pid, (ticks, start, _, _) in cur["procs"].items():
        was = prev["procs"].get(pid)
        if was and was[1] == start:
            ours += max(0, ticks - was[0])
        elif start >= prev["at"]:
            ours += ticks
    busy = 100 * max(0, cur["busy"] - prev["busy"]) / span
    return busy, min(busy, 100 * ours / span)


_CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


_CPU_PREV: dict | None = None


_CPU_PREV_MAX_AGE = 30.0


def _host_usage_split() -> dict | None:
    """CPU, RAM and swap, each split into 'ours' vs 'other', for the bars.

    "Ours" is every process running as RUN_USER, plus anything in a process
    group a managed server leads -- the same servers the GPU split credits,
    and whatever else runs as that user. Sizes are kB; None off Linux.
    """
    global _CPU_PREV
    try:
        uid = pwd.getpwnam(RUN_USER).pw_uid
    except KeyError:
        uid = -1
    pgids = set()
    for pid in _managed_pids():
        try:
            pgids.add(os.getpgid(pid))
        except (ProcessLookupError, PermissionError):
            pass
    try:
        prev = _CPU_PREV
        if (prev is None
                or time.monotonic() - prev["mono"] > _CPU_PREV_MAX_AGE):
            # Nothing recent to difference against: take a short window now
            # rather than show nothing until the next redraw.
            prev = _cpu_sample(uid, pgids)
            time.sleep(0.25)
        cur = _cpu_sample(uid, pgids)
        cur["mono"] = time.monotonic()
        _CPU_PREV = cur
        mem = _read_kb_fields("/proc/meminfo")
    except (OSError, ValueError, IndexError):
        return None

    split = _cpu_split(prev, cur)
    mem_used = mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)
    swap_used = mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)
    # Shared memory mapped by several of our processes is counted once per
    # process; the cap keeps that from claiming more than is in use.
    rss = sum(p[2] for p in cur["procs"].values())
    swp = sum(p[3] for p in cur["procs"].values())
    return {
        "cpu_pct": split[0] if split else None,
        "cpu_ours_pct": split[1] if split else None,
        "cpu_temp_c": _cpu_temp_c(),
        "cpu_threads": os.cpu_count() or 0,
        "cpu_name": _cpu_name(),
        "mem_total_kb": mem.get("MemTotal", 0),
        "mem_used_kb": mem_used,
        "mem_ours_kb": min(rss, mem_used),
        "swap_total_kb": mem.get("SwapTotal", 0),
        "swap_used_kb": swap_used,
        "swap_ours_kb": min(swp, swap_used),
    }


def _fmt_kb(kb: int) -> str:
    """kB as G: one decimal under 10G, where a whole number hides too much."""
    g = kb / 1048576
    return f"{g:.1f}" if g < 10 else f"{g:.0f}"


def _stacked_bar(segvals, total, width=20):
    """[(chars, attr_key), ...] for a two-tone usage bar."""
    if total <= 0:
        return [("░" * width, _C_DIM)]
    out, used = [], 0
    for val, attr in segvals:
        n = int(round(width * max(0, val) / total))
        n = min(n, width - used)
        if n > 0:
            out.append(("█" * n, attr))
            used += n
    if used < width:
        out.append(("░" * (width - used), _C_DIM))
    return out


def _level_color(pct):
    """btop's meter gradient in three steps: green, then yellow, then red."""
    return _C_GREEN if pct < 50 else _C_YELLOW if pct < 80 else _C_RED


def _meter(pct, width=8):
    """[(chars, attr_key), ...] for a btop-style meter.

    Each cell takes the colour of the level it stands for rather than of the
    current reading, so a full meter runs green into red like btop's does.
    """
    if pct is None:
        return [("·" * width, _C_DIM)]
    filled = int(round(width * max(0.0, min(100.0, pct)) / 100))
    out = []
    for i in range(width):
        key = _level_color(100 * (i + 0.5) / width) if i < filled else _C_DIM
        char = "■" if i < filled else "·"
        if out and out[-1][1] == key:
            out[-1] = (out[-1][0] + char, key)
        else:
            out.append((char, key))
    return out


def _temp_color(c):
    # V100/A100-class cards start slowing down in the high 80s.
    return _C_GREEN if c < 70 else _C_YELLOW if c < 85 else _C_RED


def _gpu_bar_line(g, width=20):
    import curses
    dim = curses.color_pair(_C_DIM)
    segs = _stacked_bar(
        [(g["ours_mb"], _C_GREEN), (g["other_mb"], _C_YELLOW)],
        g["total_mb"], width)
    line = [("  ", 0),
            (f"GPU{g['index']} ", curses.A_BOLD),
            ("[", dim)]
    for text, attr in segs:
        line.append((text, curses.color_pair(attr)))
    line.append(("] ", dim))
    line.append((f"{g['used_mb'] // 1024}/{g['total_mb'] // 1024}G".ljust(7),
                 dim))

    # Compute, temperature and power, laid out the way btop's GPU box does.
    util = g.get("util_pct")
    line.append(("  use ", dim))
    for text, key in _meter(util):
        line.append((text, curses.color_pair(key)))
    line.append(((f" {util:.0f}%" if util is not None else " -").ljust(5),
                 curses.color_pair(_level_color(util)) if util else dim))

    temp = g.get("temp_c")
    line.append(((f" {temp:.0f}°C" if temp is not None else " -").ljust(6),
                 curses.color_pair(_temp_color(temp)) if temp is not None
                 else dim))

    power, limit = g.get("power_w"), g.get("power_limit_w")
    line.append(("  pwr ", dim))
    ppct = 100 * power / limit if power is not None and limit else None
    for text, key in _meter(ppct):
        line.append((text, curses.color_pair(key)))
    if power is None:
        watts = " -"
    elif limit:
        watts = f" {power:.0f}/{limit:.0f}W"
    else:
        watts = f" {power:.0f}W"
    line.append((watts.ljust(10),
                 curses.color_pair(_level_color(ppct)) if ppct is not None
                 else dim))

    line.append((" " + g["name"][:22], dim))
    return line


def _split_bar(label, ours, used, total, width=20):
    """`label [ours|other|free]` -- the GPU bar's two tones, for any total."""
    import curses
    dim = curses.color_pair(_C_DIM)
    segs = _stacked_bar(
        [(ours, _C_GREEN), (max(0, used - ours), _C_YELLOW)], total, width)
    line = [(f"{label:<5}", curses.A_BOLD), ("[", dim)]
    for text, attr in segs:
        line.append((text, curses.color_pair(attr)))
    line.append(("] ", dim))
    return line


def _cpu_bar_line(h, width=20):
    import curses
    dim = curses.color_pair(_C_DIM)
    pct, ours = h["cpu_pct"], h["cpu_ours_pct"]
    line = [("  ", 0)] + _split_bar("CPU", ours or 0, pct or 0, 100, width)
    # Padded to the memory figure's column, so the temperature lines up with
    # the GPUs' readings rather than floating.
    line.append(((f"{pct:.0f}%" if pct is not None else "-").ljust(7),
                 curses.color_pair(_level_color(pct)) if pct is not None
                 else dim))
    temp = h["cpu_temp_c"]
    line.append(((f"  {temp:.0f}°C" if temp is not None else "  -").ljust(8),
                 curses.color_pair(_temp_color(temp)) if temp is not None
                 else dim))
    line.append((f"  {h['cpu_threads']} threads  {h['cpu_name'][:30]}", dim))
    return line


def _mem_bar_line(h, width=20):
    """RAM and swap side by side, each split like the GPU memory bars."""
    import curses
    dim = curses.color_pair(_C_DIM)
    tot, used = h["mem_total_kb"], h["mem_used_kb"]
    line = [("  ", 0)] + _split_bar("RAM", h["mem_ours_kb"], used, tot, width)
    line.append((f"{_fmt_kb(used)}/{_fmt_kb(tot)}G".ljust(9), dim))
    stot = h["swap_total_kb"]
    if stot:
        sused = h["swap_used_kb"]
        line += [(" ", 0)] + _split_bar("Swap", h["swap_ours_kb"], sused,
                                         stot, width)
        line.append((f"{_fmt_kb(sused)}/{_fmt_kb(stot)}G", dim))
    else:
        line += [(" ", 0), ("Swap ", curses.A_BOLD), ("none", dim)]
    return line


def _run_user_ids() -> tuple[int, int, list[int], str]:
    """(uid, gid, supplementary gids, home) for RUN_USER."""
    try:
        pw = pwd.getpwnam(RUN_USER)
    except KeyError:
        _die(f"user {RUN_USER!r} does not exist on this host")
    extra = [g.gr_gid for g in grp.getgrall() if pw.pw_name in g.gr_mem]
    if pw.pw_gid not in extra:
        extra.append(pw.pw_gid)
    return pw.pw_uid, pw.pw_gid, sorted(set(extra)), pw.pw_dir


def _spawn(argv: list[str], env: dict[str, str], log_path: str,
           home: str) -> subprocess.Popen:
    """Start the server as RUN_USER in its own session.

    Popen's user=/group= drop privileges between fork and exec, so the pid we
    get back is the real process (no runuser/su wrapper in the way).
    start_new_session gives it its own process group, which is what makes a
    clean group-kill possible when SIGTERM is not enough.
    """
    uid, gid, extra, _ = _run_user_ids()
    logf = open(log_path, "a", buffering=1)
    logf.write(f"\n=== launch {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    logf.write(f"$ {' '.join(argv)}\n\n")
    logf.flush()
    try:
        return subprocess.Popen(
            argv,
            cwd=home,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            user=uid,
            group=gid,
            extra_groups=extra,
        )
    finally:
        logf.close()


def _http(url: str, *, method: str = "GET", data: bytes | None = None,
          api_key: str = "", timeout: float = 10.0):
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    return urllib.request.urlopen(req, timeout=timeout)


def _print_log_tail(path: str, n: int = 25):
    if not os.path.exists(path):
        return
    print(f"\n  --- last {n} lines of {path} ---")
    try:
        with open(path, errors="replace") as f:
            lines = f.readlines()[-n:]
        for line in lines:
            print("  " + line.rstrip())
    except OSError as e:
        print(f"  (could not read log: {e})")
    print()


def _signal_and_wait(name: str, pid: int, timeout: int) -> bool:
    """SIGTERM, then escalate to a group kill. True if it exited cleanly.

    Strata's server traps SIGTERM to stop its engine child, so the polite
    signal is what avoids orphaned GPU memory. The group kill is the backstop.
    """
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except PermissionError:
        print(f"  No permission to signal pid {pid}")
        return False

    deadline = time.time() + timeout
    while time.time() < deadline:
        # Reap as we go: when this process is the server's parent, an unreaped
        # exit lingers as a zombie and would read as "still running".
        _reap_children()
        if not _pid_alive(pid):
            return True
        time.sleep(0.5)

    print(f"  {name} did not stop within {timeout}s; killing process group.")
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    for _ in range(20):
        _reap_children()
        if not _pid_alive(pid):
            return True
        time.sleep(0.25)
    return not _pid_alive(pid)


def _stream_completion(port: int, model_id: str, api_key: str, prompt: str,
                       max_tokens: int, freeze_timeout: float) -> dict:
    """One streaming chat completion, timing every token.

    Returns token_times (monotonic stamps), ttft, text and a stall count.
    Raises RuntimeError if the stream goes quiet for freeze_timeout.
    """
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }).encode()

    start = time.monotonic()
    token_times: list[float] = []
    chunks: list[str] = []
    reasoning: list[str] = []
    stalls = 0
    last = start

    with _http(f"http://127.0.0.1:{port}/v1/chat/completions",
               method="POST", data=body, api_key=api_key,
               timeout=freeze_timeout) as r:
        for raw in r:
            now = time.monotonic()
            if now - last > freeze_timeout:
                raise RuntimeError(f"stream stalled for {freeze_timeout}s")
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            for choice in obj.get("choices", []):
                delta = choice.get("delta") or {}
                # Reasoning models (Qwen3.6 MTP and friends) send their output
                # as reasoning_content with content set to "". Counting only
                # content would time those runs as producing nothing at all.
                piece = delta.get("content")
                think = delta.get("reasoning_content")
                if piece or think:
                    if token_times and now - token_times[-1] > 2.0:
                        stalls += 1
                    token_times.append(now)
                    if piece:
                        chunks.append(piece)
                    if think:
                        reasoning.append(think)
            last = now

    return {
        "token_times": token_times,
        "ttft": (token_times[0] - start) if token_times else 0.0,
        "total": (token_times[-1] - start) if token_times else 0.0,
        "text": "".join(chunks),
        "reasoning": "".join(reasoning),
        "stalls": stalls,
    }


def _steady_tps(token_times: list[float], window: float) -> float:
    """Best sustained tokens/sec over a sliding window.

    A mid-stream stall drags the mean down and hides what the server actually
    sustains, so the headline number comes from the best window instead.

    Only near-full windows count. Streamed chunks can carry several tokens and
    arrive back-to-back, so a handful of them spanning milliseconds yields an
    enormous instantaneous rate that is a burst, not a sustained one. A
    generation shorter than one window has no steady state to report at all,
    and gets the honest overall rate instead.
    """
    n = len(token_times)
    span_all = token_times[-1] - token_times[0] if n >= 2 else 0.0
    # Too few tokens, or all of them delivered in one burst: there is no
    # sustained rate here. Report nothing rather than a number like 600 tok/s
    # derived from 13 chunks that landed 20ms apart. Callers show "n/a".
    if n < STEADY_MIN_TOKENS or span_all < STEADY_MIN_SPAN:
        return 0.0
    if span_all < window:
        return (n - 1) / span_all

    best, left = 0.0, 0
    for right in range(1, n):
        while token_times[right] - token_times[left] > window:
            left += 1
        span = token_times[right] - token_times[left]
        if span >= window * 0.8:
            best = max(best, (right - left) / span)
    return best or (n - 1) / span_all



def _run_user_owned(path: str) -> None:
    """Hand a folder or file the manager made to RUN_USER, who must write it."""
    try:
        pw = pwd.getpwnam(RUN_USER)
        os.chown(path, pw.pw_uid, pw.pw_gid)
    except (KeyError, OSError):
        pass


def _ensure_dirs():
    os.makedirs(STATE_DIR, exist_ok=True)
    for d in (LOG_DIR, PROFILE_DIR, PACK_DIR, EXPERT_CACHE_DIR, MODELS_DIR, RUN_HOME):
        if not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
            _run_user_owned(d)


def _log_path(key: str) -> str:
    return os.path.join(LOG_DIR, f"{_safe_name(key)}.log")


def _engine_log_path(key: str) -> str:
    return os.path.join(LOG_DIR, f"{_safe_name(key)}.engine.log")


def _endpoint_url(port: int) -> str:
    return f"{PUBLIC_SCHEME}://{PUBLIC_HOST}:{port}/v1"


def _api_key() -> str:
    """The key servers are started with: configured, else minted once.

    Kept in a root-only file and written into each 0600 run config (owned by
    the server's account), so it never appears on a command line."""
    if API_KEY:
        return API_KEY
    try:
        with open(KEY_FILE) as f:
            key = f.read().strip()
        if key:
            return key
    except OSError:
        pass
    _ensure_dirs()
    key = "sk-strata-" + secrets.token_urlsafe(24)
    fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key + "\n")
    return key


def _client_key() -> str:
    key = _api_key()
    return "" if key.lower() == "none" else key


# =============================================================================
# MODELS
# =============================================================================

_MODELS: list[ml.ModelInfo] | None = None
_TABLES: dict[tuple[str, str], tuple] = {}


def _models(refresh: bool = False) -> list[ml.ModelInfo]:
    global _MODELS
    if refresh or _MODELS is None:
        _MODELS = ml.scan_all(HF_HOMES, MODELS_DIR)
    return _MODELS


def _resolve_model(name: str) -> ml.ModelInfo:
    m = ml.match_model(_models(), name)
    if not m:
        hits = [x.repo_id for x in _models() if name.lower() in x.repo_id.lower()]
        if hits:
            _die(f"{name!r} is ambiguous: {', '.join(hits[:6])}")
        _die(f"no model matching {name!r} in {', '.join(HF_HOMES + [MODELS_DIR])}")
    return m


def _variant_info(m: ml.ModelInfo, variant: str):
    """(files, table, compat) for one quant, read once per process."""
    key = (m.repo_id, variant)
    if key not in _TABLES:
        files = ml.variant_files(m, variant)
        tab = ml.gguf_table(files) if files else None
        compat = (ml.strata_compat(tab) if tab
                  else ml.Compat(False, "", ["unreadable GGUF"]))
        _TABLES[key] = (files, tab, compat)
    return _TABLES[key]


def _gguf_sampling(tab) -> dict:
    """The model card's sampling, as the GGUF carries it (general.sampling.*)."""
    if not tab:
        return {}
    out = {}
    for src, dst in (("temp", "temperature"), ("top_p", "top_p"),
                     ("top_k", "top_k"), ("min_p", "min_p")):
        v = tab.meta.get(f"general.sampling.{src}")
        if isinstance(v, (int, float)):
            out[dst] = round(float(v), 4) if dst != "top_k" else int(v)
    return out


def _ram_avail() -> int:
    try:
        return _read_kb_fields("/proc/meminfo").get("MemAvailable", 0) * 1024
    except OSError:
        return 0


def _plan_for(tab, compat, prof: sp.Profile, free: bool = False) -> sp.TierPlan:
    """The tier plan for a profile: on free VRAM now, or on the cards' totals."""
    gpus = {g["index"]: g for g in _gpus(refresh=free)}
    mb = (lambda g: (g["total_mb"] - g["used_mb"]) if free else g["total_mb"])
    main = gpus.get(int(prof.gpu or 0))
    peer = gpus.get(int(prof.peer_gpu)) if prof.peer_gpu != "" else None
    main_free = (mb(main) << 20) if main else 32 << 30
    if prof.expert_vram_gib:
        main_free = min(main_free, int(prof.expert_vram_gib * sp.GIB)
                        + compat.dense_bytes + sp.ENGINE_OVERHEAD + sp.ENGINE_RESERVE
                        + sp.kv_bytes_per_token(tab) * prof.context)
    max_layer = compat.expert_bytes // max(1, compat.layers)
    return sp.plan_tiers(compat.expert_bytes, compat.dense_bytes, max_layer,
                         sp.kv_bytes_per_token(tab) * prof.context, main_free,
                         (mb(peer) << 20) if peer else None, _ram_avail(),
                         allow_file=prof.offload)


def _best_variant(m: ml.ModelInfo) -> str:
    """The biggest compatible quant whose experts all fit in VRAM, else the
    smallest compatible one. Strata-tuned (ST-) quants win a tie."""
    ok = []
    for v in m.variant_names():
        _files, tab, c = _variant_info(m, v)
        if c.ok:
            ok.append((v, tab, c))
    if not ok:
        return ""
    two = len(_gpus()) > 1
    probe = sp.Profile(context=32768, peer_gpu="1" if two else "")
    fitting = [v for v, tab, c in ok
               if _plan_for(tab, c, probe).mode in ("one-gpu", "peer")]
    pool = fitting or [ok[0][0]]
    return max(pool, key=lambda v: (m.variants.get(v, 0), v.startswith("ST-")))


def _profiles_for(m: ml.ModelInfo, variant: str = "") -> tuple[dict[str, sp.Profile], str]:
    """(profiles, where they came from). A profiles.toml beside the run configs
    wins; without one they are derived from the GGUF and the GPUs."""
    path = sp.profile_path(PROFILE_DIR, _safe_name(m.repo_id))
    if os.path.isfile(path):
        try:
            return sp.load_profiles(path), path
        except (OSError, ValueError) as e:
            _die(str(e))
    v = variant or _best_variant(m)
    if not v:
        return {}, "no compatible quant"
    _files, tab, c = _variant_info(m, v)
    return (sp.auto_profiles(tab, c, sorted(_gpus(), key=lambda g: g["index"]),
                             _ram_avail(), v, _gguf_sampling(tab)),
            "auto (no profiles.toml)")


# =============================================================================
# LAUNCH
# =============================================================================

@dataclass
class Launch:
    model: ml.ModelInfo
    variant: str
    files: list[str]
    tab: object
    compat: ml.Compat
    profile: sp.Profile
    profile_source: str
    port: int = 0
    plan: sp.TierPlan | None = None
    env: dict = field(default_factory=dict)
    cfg: dict = field(default_factory=dict)
    cfg_path: str = ""

    @property
    def key(self) -> str:
        return self.model.repo_id

    @property
    def served_name(self) -> str:
        base = self.model.repo_id.split("/")[-1]
        base = re.sub(r"-GGUF$", "", base, flags=re.IGNORECASE)
        return f"{base}-{self.variant}".lower()


_OVERRIDE_TYPES = {"context": int, "mtp": int, "parallel": int, "pool_workers": int,
                   "idle_unload_s": int, "expert_vram_gib": float, "offload": "bool",
                   "gpu": str, "peer_gpu": str, "offload_store": str, "numa": str,
                   "variant": str}


def _apply_override(prof: sp.Profile, item: str) -> None:
    """One `--set KEY=VALUE`: a profile field, `env.NAME=V`, or `arg.--flag=V`
    (an engine flag appended to the profile's args; empty V = a bare flag)."""
    key, sep, val = item.partition("=")
    key = key.strip()
    if not sep:
        _die(f"--set {item!r}: expected KEY=VALUE")
    if key.startswith("env."):
        prof.env[key[4:]] = val
    elif key.startswith("arg."):
        flag = key[4:]
        if flag in prof.args:                     # replace, do not stack
            i = prof.args.index(flag)
            has_val = i + 1 < len(prof.args) and not str(prof.args[i + 1]).startswith("--")
            del prof.args[i:i + (2 if has_val else 1)]
        prof.args += [flag] + ([val] if val != "" else [])
    elif key in _OVERRIDE_TYPES:
        kind = _OVERRIDE_TYPES[key]
        try:
            if kind == "bool":
                v = val.strip().lower() in ("1", "true", "yes", "on")
            elif key == "peer_gpu" and val.strip().lower() in ("", "off", "none", "-"):
                v = ""
            else:
                v = kind(val)
        except ValueError:
            _die(f"--set {item!r}: {key} wants {getattr(kind, '__name__', kind)}")
        setattr(prof, key, v)
    else:
        _die(f"--set {item!r}: unknown key (one of {', '.join(_OVERRIDE_TYPES)}, env.NAME, arg.--flag)")


def _resolve_launch(m: ml.ModelInfo, args) -> Launch:
    profiles, source = _profiles_for(m, getattr(args, "variant", "") or "")
    if not profiles:
        _die(f"{m.repo_id} has no quant Strata can load -- see "
             f"`strata_manager.py check {m.repo_id}`, or make one with `requant`")
    name = getattr(args, "profile", None) or "default"
    if name not in profiles:
        _die(f"no profile {name!r} for {m.repo_id}: {', '.join(profiles)}")
    prof = sp.Profile(**{**profiles[name].__dict__})
    prof.sampling, prof.env, prof.args = dict(prof.sampling), dict(prof.env), list(prof.args)

    # Command-line overrides: last word, never saved.
    if getattr(args, "variant", None):
        prof.variant = args.variant
    if getattr(args, "context", None):
        prof.context = int(args.context)
    if getattr(args, "mtp", None) is not None:
        prof.mtp = int(args.mtp)
    if getattr(args, "parallel", None):
        prof.parallel = int(args.parallel)
    if getattr(args, "gpu", None) is not None:
        prof.gpu = str(args.gpu)
    if getattr(args, "peer_gpu", None) is not None:
        prof.peer_gpu = "" if str(args.peer_gpu).lower() in ("", "off", "none", "-") else str(args.peer_gpu)
    if getattr(args, "offload", None) is not None:
        prof.offload = bool(args.offload)
    if getattr(args, "expert_vram", None) is not None:
        prof.expert_vram_gib = float(args.expert_vram)
    for item in getattr(args, "set", None) or []:
        _apply_override(prof, item)

    variant = prof.variant or _best_variant(m)
    if variant not in m.variants:
        _die(f"{m.repo_id} has no quant {variant!r}: {', '.join(m.variant_names())}")
    if prof.peer_gpu != "" and prof.peer_gpu == prof.gpu:
        _die(f"peer GPU {prof.peer_gpu} is the main GPU")
    files, tab, compat = _variant_info(m, variant)
    if not compat.ok:
        print(f"\n  {m.repo_id} {variant} cannot be loaded by Strata:")
        for line in ml.summarize_problems(compat.problems, 6):
            print(f"    - {line}")
        print(f"\n  `strata_manager.py requant {m.repo_id}` makes a quant it can load.\n")
        sys.exit(1)
    lb = Launch(model=m, variant=variant, files=files, tab=tab, compat=compat,
                profile=prof, profile_source=source)
    lb.plan = _plan_for(tab, compat, prof)
    return lb


def _pack_dir(lb: Launch) -> str:
    return os.path.join(PACK_DIR, f"{_safe_name(lb.key)}-{lb.variant}".lower())


def _expert_file(lb: Launch) -> str:
    return os.path.join(EXPERT_CACHE_DIR, f"{_safe_name(lb.key)}-{lb.variant}.experts")


def _build_config(lb: Launch) -> None:
    """Strata's run config and the server's environment, from the profile."""
    p = lb.profile
    args = ["--native", lb.files[0], "--max-context", str(p.context),
            "--prefill", "auto", "--mtp", str(p.mtp)]
    if p.expert_vram_gib:
        args += ["--expert-vram", f"{p.expert_vram_gib:g}"]
    if p.pool_workers:
        args += ["--pool-workers", str(p.pool_workers)]
    args += [str(a) for a in p.args]
    key = _api_key()
    cfg = {
        "exe": STRATA_ENGINE,
        "args": args,
        "cwd": STRATA_SRC,
        "tokenizer": os.path.join(_pack_dir(lb), "tokenizer"),
        "model_name": lb.served_name,
        "aliases": [re.sub(r"-GGUF$", "", lb.key.split("/")[-1], flags=re.I).lower()],
        "arch": lb.compat.arch,
        "cuda": 12,
        "log": _engine_log_path(lb.key),
        "port": lb.port,
        "host": BIND_HOST,
        "api_key": key,
    }
    if p.sampling:
        cfg["sampling"] = dict(p.sampling)
    if p.parallel > 1:
        cfg["parallel"] = p.parallel
    if p.idle_unload_s:
        cfg["idle_unload_s"] = p.idle_unload_s
    if p.offload:
        # A prompt chunk whose experts come off the drive can take minutes, and
        # the server's default watchdog (300 s, each chunk at most 3x the last)
        # ends the engine mid-prompt.
        cfg["engine_silence_s"] = OFFLOAD_SILENCE_S
    lb.cfg = cfg

    # nvidia-smi numbers cards in PCI order; CUDA's default is fastest-first.
    # Pinning the order makes the profile's GPU numbers mean the same card
    # to both. Inside the engine the main card is device 0, the peer device 1.
    cards = [p.gpu] + ([p.peer_gpu] if p.peer_gpu != "" else [])
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": ",".join(cards)}
    if p.peer_gpu != "":
        env["STRATA_Q36_PEER_GPU"] = "1"
    if p.offload:
        if p.offload_store == "copy":
            env["STRATA_Q36_EXPERT_FILE"] = _expert_file(lb)
        else:
            env["STRATA_Q36_EXPERTS_IN_PLACE"] = "1"
    env.update({str(k): str(v) for k, v in p.env.items()})
    lb.env = env
    lb.cfg_path = os.path.join(PROFILE_DIR, _safe_name(lb.key),
                               f"run-{p.name}-{lb.variant}.json".lower())


def _write_config(lb: Launch) -> None:
    d = os.path.dirname(lb.cfg_path)
    os.makedirs(d, exist_ok=True)
    _run_user_owned(d)
    tmp = lb.cfg_path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(lb.cfg, f, indent=1)
    _run_user_owned(tmp)
    os.replace(tmp, lb.cfg_path)


def _child_env(extra_env: dict[str, str]) -> dict[str, str]:
    """A clean environment for the server, not root's inherited one."""
    env = {
        "HOME": RUN_HOME,
        "USER": RUN_USER,
        "LOGNAME": RUN_USER,
        "SHELL": "/usr/bin/bash",
        "PATH": CHILD_PATH,
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "PYTHONUNBUFFERED": "1",
        "STRATA_GGUF_PY": GGUF_PY,
    }
    env.update(extra_env)
    return env


_NUMA_ARGS = {"interleave": ["--interleave=all"],
              "node0": ["--cpunodebind=0", "--preferred=0"],
              "node1": ["--cpunodebind=1", "--preferred=1"]}


def _server_argv(lb: Launch) -> list[str]:
    # The policy is inherited by the engine the server starts, which is the
    # process doing the CPU expert work.
    numa = (["/usr/bin/numactl"] + _NUMA_ARGS[lb.profile.numa]) if lb.profile.numa else []
    # --offline: no remote image fetches or MCP subprocesses from requests.
    return numa + [STRATA_PYTHON, "-m", "serve.server", "--engine", "strata",
            "--config", lb.cfg_path, "--port", str(lb.port),
            "--host", BIND_HOST, "--offline"]


def _ensure_tokenizer(lb: Launch) -> None:
    """Strata reads the GGUF itself but wants the tokenizer unpacked beside it
    (a few MB, made once per model and quant)."""
    pack = _pack_dir(lb)
    if os.path.isfile(os.path.join(pack, "tokenizer", "vocab.json")):
        return
    os.makedirs(pack, exist_ok=True)
    _run_user_owned(pack)
    print("  Unpacking the tokenizer from the GGUF ...")
    uid, gid, extra, _ = _run_user_ids()
    r = subprocess.run(
        [STRATA_PYTHON, os.path.join(STRATA_SRC, "tools", "strata_tokenizer.py"),
         "--gguf", lb.files[0], "--out", pack],
        cwd=STRATA_SRC, env=_child_env({}), user=uid, group=gid,
        extra_groups=extra, capture_output=True, text=True)
    if r.returncode != 0:
        _die(f"tokenizer unpack failed:\n{r.stdout[-800:]}{r.stderr[-800:]}")


def _gpu_holders(indices: set[int]) -> list[dict]:
    """Processes other than ours holding memory on these cards."""
    ours = _managed_pids()
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            timeout=6).stdout
        uuids = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=6).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    idx = {}
    for line in uuids.strip().splitlines():
        i, _, u = line.partition(",")
        if i.strip().isdigit():
            idx[u.strip()] = int(i)
    out = []
    for line in apps.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4 or not parts[1].isdigit():
            continue
        gi = idx.get(parts[0])
        pid = int(parts[1])
        if gi in indices and pid not in ours:
            try:
                mine = os.getpgid(pid) in {os.getpgid(p) for p in ours}
            except (ProcessLookupError, PermissionError):
                mine = False
            if not mine:
                out.append({"gpu": gi, "pid": pid, "mb": int(parts[2] or 0),
                            "name": os.path.basename(parts[3])})
    return out


def _wait_for_gpus(lb: Launch, wait_s: int, force: bool) -> None:
    """Refuse to load onto cards another server is using -- or wait for them.

    Unsloth Studio on this box unloads after its idle TTL, so waiting is often
    all it takes; nothing here ever stops someone else's server."""
    p = lb.profile
    cards = {int(p.gpu)} | ({int(p.peer_gpu)} if p.peer_gpu != "" else set())
    deadline = time.time() + max(0, wait_s)
    said = False
    while True:
        busy = [h for h in _gpu_holders(cards) if h["mb"] > 1024]
        if not busy or force:
            if busy:
                print("  --force: loading beside "
                      + ", ".join(f"{h['name']} (GPU{h['gpu']} {h['mb'] // 1024}G)" for h in busy))
            return
        if time.time() >= deadline:
            lines = "\n".join(f"      GPU{h['gpu']}: {h['name']} pid {h['pid']} "
                              f"{h['mb'] / 1024:.1f}G" for h in busy)
            _die(f"the cards this profile needs are in use:\n{lines}\n"
                 f"  Wait for them (--wait-gpu SECONDS), pick other cards, "
                 f"or --force to load anyway.")
        if not said:
            print(f"  Waiting up to {wait_s}s for GPU(s) "
                  f"{','.join(str(c) for c in sorted(cards))} to be released by: "
                  + ", ".join(sorted({h['name'] for h in busy})))
            said = True
        time.sleep(10)


def _probe_ready(port: int, timeout: float = 0.8, log_path: str = "") -> bool:
    """Serving with the model loaded (Strata's /health says so), not merely
    listening. `log_path` is accepted for the ported callers and unused."""
    try:
        with _http(f"http://127.0.0.1:{port}/health", timeout=timeout) as r:
            return bool(json.loads(r.read() or b"{}").get("loaded"))
    except (urllib.error.URLError, OSError, ValueError):
        return False


_PLACEMENT_RE = re.compile(r"strata-q36: (every routed expert|hybrid experts|peer tier|expert file tier|"
                           r"the packed|the experts nearly|every main layer)")


def _placement_lines(key: str) -> list[str]:
    """What the engine says about where it put the experts, latest load."""
    path = _engine_log_path(key)
    try:
        with open(path, errors="replace") as f:
            text = f.read()[-400_000:]
    except OSError:
        return []
    # The engine log is appended per start; keep the last start's lines.
    cut = text.rfind("peer tier: device")
    cut2 = text.rfind("strata-q36: loading")
    start = max(cut if cut >= 0 else 0, cut2 if cut2 >= 0 else 0)
    lines = [l.strip() for l in text[max(0, start - 2000):].splitlines()
             if _PLACEMENT_RE.search(l)]
    return [l.replace("strata-q36: ", "") for l in lines[-4:]]


def _print_launch_plan(lb: Launch) -> None:
    p = lb.profile
    c = lb.compat
    print(f"\n  {lb.key}  [{lb.variant}]  profile {p.name}  ({lb.profile_source})")
    if p.note:
        print(f"    {p.note}")
    print(f"    weights   experts {c.expert_bytes / sp.GIB:.1f}G + dense {c.dense_bytes / sp.GIB:.1f}G, "
          f"{c.layers} expert layers ({lb.compat.arch})")
    print(f"    context   {p.context:,} tokens (KV {lb.plan.kv / sp.GIB:.1f}G on GPU{p.gpu})")
    print(f"    tiers     {p.tiers()}: {lb.plan.summary()}")
    for n in lb.plan.notes:
        print(f"              ! {n}")
    print(f"    mtp       {p.mtp or 'off'}    parallel {p.parallel}"
          + (f"    expert VRAM {p.expert_vram_gib:g}G" if p.expert_vram_gib else ""))
    if p.sampling:
        print("    sampling  " + "  ".join(f"{k}={v}" for k, v in p.sampling.items()))
    if p.offload and p.offload_store == "copy":
        f = _expert_file(lb)
        state = ("present" if os.path.exists(f + ".stamp")
                 else f"written on first start (~{c.expert_bytes / sp.GIB:.0f}G)")
        print(f"    offload   copy {f}  [{state}]")
    elif p.offload:
        print("    offload   in place: the GGUF's mapping (page cache + NVMe), no copy")
    if p.numa:
        print(f"    numa      {p.numa}")
    print("    env       " + " ".join(f"{k}={v}" for k, v in lb.env.items()))


def cmd_start(args):
    _ensure_dirs()
    state, _ = _prune_dead(_load_state())
    m = _resolve_model(args.model)
    if m.repo_id in state["models"]:
        e = state["models"][m.repo_id]
        _die(f"{m.repo_id} is already running on port {e['port']} (pid {e['pid']})")
    lb = _resolve_launch(m, args)
    lb.port = int(args.port) if args.port else _next_port(state)
    if args.port and (int(args.port) not in PORT_POOL or not _port_free(int(args.port))):
        _die(f"port {args.port} is outside {PORT_POOL_LABEL} or in use")
    _build_config(lb)
    _print_launch_plan(lb)
    if lb.plan.mode == "no-fit":
        if not args.force:
            _die("this profile does not fit (see above); --force to try anyway")
    print(f"    config    {lb.cfg_path}")
    print(f"    endpoint  {_endpoint_url(lb.port)}   model {lb.served_name}\n")
    if args.dry_run:
        print("  $ " + " ".join(_server_argv(lb)) + "\n")
        return

    for path in (STRATA_ENGINE, STRATA_PYTHON, os.path.join(STRATA_SRC, "serve", "server.py")):
        if not os.path.exists(path):
            _die(f"{path} is missing -- run `strata_manager.py doctor`")
    _wait_for_gpus(lb, args.wait_gpu, args.force)
    _ensure_tokenizer(lb)
    _write_config(lb)

    log = _log_path(lb.key)
    _rotate_log(log)
    _rotate_log(_engine_log_path(lb.key))
    proc = _spawn(_server_argv(lb), _child_env(lb.env), log, STRATA_SRC)
    state["models"][lb.key] = {
        "pid": proc.pid, "port": lb.port, "variant": lb.variant,
        "profile": lb.profile.name, "tiers": lb.profile.tiers(),
        "context": lb.profile.context, "plan": lb.plan.mode,
        "served": lb.served_name, "config": lb.cfg_path, "log": log,
        "gpus": lb.env["CUDA_VISIBLE_DEVICES"], "started": time.time(),
    }
    _save_state(state)
    print(f"  Started pid {proc.pid}, log {log}")
    if args.no_wait:
        return
    _wait_ready(lb.key, proc.pid, lb.port, args.timeout or LOAD_TIMEOUT_SEC)


def _wait_ready(key: str, pid: int, port: int, timeout: int) -> bool:
    """Poll until loaded, echoing the engine's placement lines as they land."""
    print(f"  Loading (up to {timeout}s; Ctrl-C stops waiting, not the server) ...")
    t0 = time.time()
    seen: set[str] = set()
    try:
        while time.time() - t0 < timeout:
            _reap_children()
            if not _pid_alive(pid):
                print("\n  The server exited during load.")
                _print_log_tail(_log_path(key), 20)
                _print_log_tail(_engine_log_path(key), 20)
                return False
            for line in _placement_lines(key):
                if line not in seen:
                    seen.add(line)
                    print(f"    · {line}")
            if _probe_ready(port, timeout=2.0):
                print(f"\n  Ready after {_fmt_secs(time.time() - t0)}: {_endpoint_url(port)}\n")
                return True
            time.sleep(3)
    except KeyboardInterrupt:
        print("\n  Stopped waiting; the server keeps loading. `status` shows when it is ready.\n")
        return False
    print(f"\n  Not ready after {timeout}s; still running (pid {pid}). Check `logs {key}`.\n")
    return False


def _fmt_secs(s: float) -> str:
    s = int(s)
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def cmd_stop(args):
    state, _ = _prune_dead(_load_state())
    key = args.model
    if key not in state["models"]:
        m = ml.match_model(_models(), args.model)
        key = m.repo_id if m else args.model
    if key not in state["models"]:
        running = ", ".join(sorted(state["models"])) or "none"
        _die(f"{key} is not running. Running: {running}")
    e = state["models"][key]
    print(f"\n  Stopping {key} (pid {e['pid']}, port {e['port']}) ...")
    # Strata's server takes SIGTERM as "stop the engine and exit", which is
    # what frees the GPUs cleanly; the group kill is the backstop.
    ok = _signal_and_wait(key, int(e["pid"]), STOP_TIMEOUT_SEC)
    state["models"].pop(key, None)
    _save_state(state)
    print("  Stopped.\n" if ok else "  Stop may have failed; check status.\n")


def cmd_stop_all(args):
    running = _get_running()
    if not running:
        print("\n  Nothing running.\n")
        return
    for name in list(running):
        try:
            cmd_stop(argparse.Namespace(model=name))
        except SystemExit:
            print(f"  Could not stop {name}; continuing.")


def cmd_restart(args):
    running = _get_running()
    m = _resolve_model(args.model)
    e = running.get(m.repo_id)
    if e:
        cmd_stop(argparse.Namespace(model=m.repo_id))
    ns = _start_namespace(model=m.repo_id,
                          profile=args.profile or (e or {}).get("profile"),
                          variant=args.variant or (e or {}).get("variant"),
                          port=args.port or (e or {}).get("port"))
    cmd_start(ns)


def _start_namespace(**kw) -> argparse.Namespace:
    base = dict(model=None, profile=None, variant=None, port=None, context=None,
                mtp=None, parallel=None, gpu=None, peer_gpu=None,
                offload=None, expert_vram=None, set=None, dry_run=False,
                no_wait=False, timeout=None, wait_gpu=0, force=False)
    base.update(kw)
    return argparse.Namespace(**base)


def _status_live(port: int) -> dict | None:
    """Strata's /status: whether it is answering, and its live speed."""
    try:
        with _http(f"http://127.0.0.1:{port}/status", api_key=_client_key(),
                   timeout=2.0) as r:
            return json.loads(r.read() or b"{}")
    except (urllib.error.URLError, OSError, ValueError):
        return None


def cmd_status(args):
    running = _get_running()
    print()
    if not running:
        print("  No Strata servers running.\n")
    for key, e in sorted(running.items(), key=lambda x: x[1]["port"]):
        port = int(e["port"])
        ready = _probe_ready(port)
        live = _status_live(port) if ready else None
        state = "ready" if ready else "loading"
        if live and live.get("busy"):
            state = f"busy {live.get('tokens_per_s', 0):.0f} tok/s"
        print(f"  ● {key}  [{e.get('variant')}]  profile {e.get('profile')}  "
              f"{e.get('tiers')}  ctx {e.get('context', 0):,}")
        print(f"      pid {e['pid']}  up {_fmt_uptime(e['started'])}  {state}  "
              f"{_endpoint_url(port)}  model {e.get('served')}")
        for line in _placement_lines(key):
            print(f"      · {line}")
    g = _gpu_usage_split()
    for x in g:
        print(f"  GPU{x['index']}  {x['used_mb'] / 1024:5.1f}/{x['total_mb'] / 1024:.0f}G  "
              f"strata {x['ours_mb'] / 1024:.1f}G  other {x['other_mb'] / 1024:.1f}G  "
              f"{x.get('util_pct') or 0:.0f}%")
    key = _client_key()
    if key:
        print(f"\n  API key: {key[:14]}…  (full key: {KEY_FILE if not API_KEY else 'STRATA_MGR_API_KEY'})")
    print()


def cmd_logs(args):
    m = ml.match_model(_models(), args.model)
    key = m.repo_id if m else args.model
    path = _engine_log_path(key) if args.engine else _log_path(key)
    if not os.path.exists(path):
        _die(f"no log at {path}")
    if args.follow:
        os.execvp("tail", ["tail", "-n", str(args.lines), "-F", path])
    _print_log_tail(path, args.lines)


# =============================================================================
# LIST / CHECK / PROFILES
# =============================================================================

def cmd_list(args):
    models = [m for m in _models(refresh=True) if m.is_gguf and not m.is_empty]
    running = _get_running()
    two = len(_gpus()) > 1
    probe = sp.Profile(context=32768, peer_gpu="1" if two else "", offload=True)
    print(f"\n  {'MODEL':<58} {'QUANT':<14} {'SIZE':>7}  STRATA")
    for m in models:
        rows = []
        for v in m.variant_names():
            _f, tab, c = _variant_info(m, v)
            if tab is None:
                continue
            if c.arch not in ml.STRATA_ARCHES and not args.all:
                continue
            if c.ok:
                plan = _plan_for(tab, c, probe)
                verdict = {"one-gpu": "ok · 1 GPU", "peer": "ok · 2 GPUs (peer)",
                           "hybrid": "ok · hybrid (RAM)", "hybrid-file": "ok · hybrid + file",
                           "no-fit": "ok · too big"}[plan.mode]
            else:
                verdict = "✗ " + ml.summarize_problems(c.problems, 1)[0][:60]
            rows.append((v, m.variants[v], verdict))
        if not rows:
            continue
        live = "*" if m.repo_id in running else " "
        src = "" if m.source == HF_HOMES[0] else (" (local)" if m.source == MODELS_DIR else " (unsloth)")
        for i, (v, size, verdict) in enumerate(rows):
            name = f"{live}{m.repo_id}{src}" if i == 0 else ""
            print(f"  {name[:58]:<58} {v[:14]:<14} {ml.human_size(size):>7}  {verdict}")
    print("\n  ok = Strata can load it; the tier is where the experts go at 32K context.")
    print("  ✗ quants can usually be fixed with `requant` from a Q8_0/BF16 of the same model.\n")


def cmd_check(args):
    m = _resolve_model(args.model)
    variants = [args.variant] if args.variant else m.variant_names()
    for v in variants:
        if v not in m.variants:
            _die(f"no quant {v!r}: {', '.join(m.variant_names())}")
        files, tab, c = _variant_info(m, v)
        print(f"\n  {m.repo_id}  [{v}]  {ml.human_size(m.variants[v])}  "
              f"({len(files)} file{'s' if len(files) != 1 else ''})")
        if tab is None:
            print("    unreadable GGUF")
            continue
        print(f"    architecture {c.arch or '?'}  →  "
              + ("loads on Strata" if c.ok else "NOT loadable"))
        if c.arch in ml.STRATA_ARCHES:
            g = lambda k: tab.num(k, "?")
            print(f"    layers {g('block_count')} (MTP {g('nextn_predict_layers')})  width "
                  f"{g('embedding_length')}  experts {g('expert_count')}/{g('expert_used_count')} "
                  f"x {g('expert_feed_forward_length')}  ctx {g('context_length')}")
            print(f"    experts {c.expert_bytes / sp.GIB:.2f}G  dense {c.dense_bytes / sp.GIB:.2f}G  "
                  f"KV {sp.kv_bytes_per_token(tab) / 1024:.0f} KB/token")
            if c.pairs:
                print("    expert types (gate/up · down → layers):")
                for (gu, d), n in sorted(c.pairs.items(), key=lambda kv: -kv[1]):
                    bad = ("" if (ml.GGML_IDS.get(gu) in ml.STRATA_GU_TYPES
                                  and ml.GGML_IDS.get(d) in ml.STRATA_D_TYPES) else "   ✗")
                    print(f"      {gu:>8} · {d:<8} {n:>3}{bad}")
        for line in ml.summarize_problems(c.problems, 8):
            print(f"    ✗ {line}")
        if c.ok:
            print("    where the experts would go (cards' total memory):")
            two = len(_gpus()) > 1
            for ctx in (32768, 65536, 131072, 262144):
                cells = []
                for label, peer, off in (("1 GPU", "", False),
                                         ("2 GPUs", "1" if two else "", False),
                                         ("2 GPUs+RAM/NVMe", "1" if two else "", True)):
                    pl = _plan_for(tab, c, sp.Profile(context=ctx, peer_gpu=peer, offload=off))
                    cells.append(f"{label}: {pl.mode:<11}")
                print(f"      {ctx // 1024:>4}K  " + "  ".join(cells))
        elif c.arch == "qwen35moe":
            print(f"    → `strata_manager.py requant {m.repo_id}` (from its Q8_0 or BF16)")
    print()


def cmd_profiles(args):
    m = _resolve_model(args.model)
    path = sp.profile_path(PROFILE_DIR, _safe_name(m.repo_id))
    if args.init:
        if os.path.exists(path) and not args.force:
            _die(f"{path} exists; --force to overwrite it")
        if os.path.exists(path):
            shutil.copy2(path, path + time.strftime(".bak.%Y%m%d-%H%M%S"))
        variant = args.variant or _best_variant(m)
        if not variant:
            _die(f"{m.repo_id} has no quant Strata can load")
        _files, tab, c = _variant_info(m, variant)
        profs = sp.auto_profiles(tab, c, sorted(_gpus(), key=lambda g: g["index"]),
                                 _ram_avail(), variant, _gguf_sampling(tab))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _run_user_owned(os.path.dirname(path))
        hdr = (f"Strata launch profiles for {m.repo_id}\n"
               f"Written by strata_manager.py {time.strftime('%Y-%m-%d')}; edit freely.\n"
               "gpu / peer_gpu are nvidia-smi numbers; peer_gpu = \"\" turns the peer tier off.\n"
               "offload = true: experts that do not fit VRAM are read from RAM / NVMe (VRAM caches the hot ones).")
        with open(path, "w") as f:
            f.write(sp.dump_profiles(profs, hdr))
        _run_user_owned(path)
        print(f"\n  Wrote {len(profs)} profiles to {path}\n")
    if args.edit:
        if not os.path.exists(path):
            _die(f"no {path} yet: run with --init first")
        os.execvp(os.environ.get("EDITOR", "nano"), [os.environ.get("EDITOR", "nano"), path])
    profiles, source = _profiles_for(m, args.variant or "")
    print(f"\n  {m.repo_id} — profiles from {source}\n")
    for p in profiles.values():
        v = p.variant or _best_variant(m)
        _f, tab, c = _variant_info(m, v)
        plan = _plan_for(tab, c, p) if c.ok else None
        print(f"  [{p.name}]  {v}  ctx {p.context:,}  {p.tiers()}  mtp {p.mtp}  "
              f"parallel {p.parallel}")
        if p.note:
            print(f"      {p.note}")
        if plan:
            print(f"      → {plan.summary()}")
            for n in plan.notes:
                print(f"        ! {n}")
    print()


# =============================================================================
# REQUANT / DOWNLOAD
# =============================================================================

# Expert layouts the engine's kernels take, named for the file tag. Dense
# weights, attention, the head and the MTP block stay at the source's type.
REQUANT_LAYOUTS = {
    "ST-IQ3X4": ("iq3_xxs", "iq4_xs", "gate/up IQ3_XXS · down IQ4_XS — ~3.5 bpw experts; a 122B fits 2x32 GB"),
    "ST-IQ4X": ("iq4_xs", "iq4_xs", "IQ4_XS throughout — ~4.25 bpw; a 122B just overflows 2x32 GB (hybrid)"),
    "ST-Q4K5": ("q4_k", "q5_k", "gate/up Q4_K · down Q5_K — ~4.8 bpw; for VRAM + file streaming"),
    "ST-Q5K6": ("q5_k", "q6_k", "gate/up Q5_K · down Q6_K — ~5.8 bpw; for VRAM + file streaming"),
}


# `--layout fix`: keep a quant as it is and upcast only the expert tensors the
# kernels refuse, to the nearest type they take that needs no imatrix. Every
# other tensor is named with its own type, which llama-quantize copies
# byte for byte (cur_type == new_type).
FIX_GU = {"IQ1_S": "IQ3_S", "IQ1_M": "IQ3_S", "Q2_K": "IQ3_S", "Q3_K": "IQ3_S",
          "IQ4_NL": "IQ4_XS", "Q5_1": "Q5_K"}
FIX_DOWN = {"Q4_K": "Q5_K", "Q2_K": "IQ4_XS", "Q3_K": "IQ4_XS", "IQ1_S": "IQ4_XS",
            "IQ1_M": "IQ4_XS", "IQ2_XXS": "IQ4_XS", "IQ2_XS": "IQ4_XS", "IQ2_S": "IQ4_XS",
            "IQ3_XXS": "IQ4_XS", "IQ3_S": "IQ4_XS"}


def _fix_types(tab) -> tuple[list[str], dict[str, int]]:
    """The tensor-type file lines for `--layout fix`, and what changes."""
    lines, changed = [], {}
    for name, (t, _b) in sorted(tab.tensors.items()):
        tn = ml.type_name(t)
        if tn.startswith("type") or tn.startswith("TRELLIS"):
            continue
        new = tn
        if re.search(r"ffn_(gate|up)_exps\.", name) and t not in ml.STRATA_GU_TYPES:
            new = FIX_GU.get(tn, "IQ4_XS")
        elif "ffn_down_exps." in name and t not in ml.STRATA_D_TYPES:
            new = FIX_DOWN.get(tn, "Q5_K")
        if new != tn:
            changed[f"{tn}->{new}"] = changed.get(f"{tn}->{new}", 0) + 1
        lines.append(f"^{re.escape(name).lower()}$={new.lower()}")
    return lines, changed


def _requant_source(m: ml.ModelInfo, wanted: str) -> str:
    if wanted:
        if wanted not in m.variants:
            _die(f"{m.repo_id} has no {wanted!r}: {', '.join(m.variant_names())}")
        return wanted
    for v in ("BF16", "F16", "Q8_0"):
        hits = [x for x in m.variants if x.split("/")[-1].upper() == v]
        if hits:
            return hits[0]
    _die(f"{m.repo_id} has no BF16/F16/Q8_0 to quantise from "
         f"(have {', '.join(m.variant_names())}); `download {m.repo_id} --include 'Q8_0/*'`")


def _find_imatrix(m: ml.ModelInfo) -> str:
    snaps = [m.snapshot] + list(m.extra_snapshots.values())
    if m.cache_dir and os.path.isdir(os.path.join(m.cache_dir, "snapshots")):
        snaps += [os.path.join(m.cache_dir, "snapshots", d)
                  for d in os.listdir(os.path.join(m.cache_dir, "snapshots"))]
    for s in dict.fromkeys(snaps):
        try:
            for name in sorted(os.listdir(s)):
                if "imatrix" in name.lower():
                    return os.path.join(s, name)
        except OSError:
            continue
    return ""


def cmd_requant(args):
    """A Strata-loadable quant from a high-precision GGUF of the same model."""
    _ensure_dirs()
    m = _resolve_model(args.model)
    layout = args.layout.upper()
    fix = layout == "FIX"
    if fix:
        if not args.source:
            _die("--layout fix needs --source: the quant to repair, e.g. UD-Q4_K_XL")
        gu = dn = ""
        about = "the source's own types, with only the refused expert tensors upcast"
    elif layout not in REQUANT_LAYOUTS:
        _die(f"unknown layout {args.layout}: fix, {', '.join(REQUANT_LAYOUTS)}")
    else:
        gu, dn, about = REQUANT_LAYOUTS[layout]
        for t in (gu, dn):
            assert ml.GGML_IDS[t.upper()] in (ml.STRATA_GU_TYPES if t == gu else ml.STRATA_D_TYPES)
    src = args.source if fix else _requant_source(m, args.source)
    if src not in m.variants:
        _die(f"{m.repo_id} has no {src!r}: {', '.join(m.variant_names())}")
    if fix:
        layout = "ST-" + re.sub(r"^UD-", "", src.split("/")[-1], flags=re.I)
    files = ml.variant_files(m, src)
    _f, tab, _c = _variant_info(m, src)
    if not tab or tab.arch != "qwen35moe":
        _die(f"{m.repo_id} {src} is '{tab.arch if tab else '?'}', not a qwen35moe model")
    imatrix = args.imatrix or _find_imatrix(m)
    base = re.sub(r"-GGUF$", "", m.repo_id.split("/")[-1], flags=re.I)
    out_dir = os.path.join(MODELS_DIR, base)
    out = os.path.join(out_dir, f"{base}-{layout}.gguf")
    if os.path.exists(out) and not args.force:
        _die(f"{out} exists; --force to rebuild it")
    try:
        busy = time.time() - os.path.getmtime(out + ".part") < 300
    except OSError:
        busy = False
    if busy and not args.dry_run:
        _die(f"{out}.part was written in the last 5 minutes: another requant is running")
    if not os.path.exists(QUANTIZE_BIN):
        _die(f"llama-quantize not found at {QUANTIZE_BIN} (STRATA_MGR_QUANTIZE_BIN)")
    argv = [QUANTIZE_BIN, "--allow-requantize"]
    if imatrix:
        argv += ["--imatrix", imatrix]
    if fix:
        lines, changed = _fix_types(tab)
        if not changed:
            _die(f"{m.repo_id} {src} already loads; nothing to fix")
        os.makedirs(out_dir, exist_ok=True)
        tfile = os.path.join(out_dir, f"{base}-{layout}.types")
        with open(tfile, "w") as f:
            f.write("\n".join(lines) + "\n")
        print("  upcasting: " + ", ".join(f"{k} ({v})" for k, v in changed.items()))
        argv += ["--tensor-type-file", tfile]
    # The MTP (nextn) layers: imatrices are collected without them, and the
    # lowest-bit IQ types refuse to quantise without one -- an hour in, on the
    # last layer. They only draft tokens, so give them IQ4_XS instead. The
    # first matching --tensor-type wins, so these go before the general ones.
    n_layers = int(tab.num("block_count", 0) or 0) if not fix else 0
    nextn = int(tab.num("nextn_predict_layers", 0) or 0) if not fix else 0
    needs_imatrix = {"iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs"}
    for li in range(n_layers - nextn, n_layers):
        for t, typ in ((r"ffn_(gate|up)_exps", gu), ("ffn_down_exps", dn)):
            if typ in needs_imatrix:
                argv += ["--tensor-type", rf"blk\.{li}\.{t}=iq4_xs"]
    if not fix:
        argv += ["--tensor-type", f"ffn_gate_exps={gu}", "--tensor-type", f"ffn_up_exps={gu}",
                 "--tensor-type", f"ffn_down_exps={dn}"]
    if args.dry_run:
        argv.append("--dry-run")
    # Base type: the source's own for everything that is not an expert, so
    # attention, shared experts, the head and the MTP block keep its precision.
    base_type = "Q8_0" if fix or src.split("/")[-1].upper() == "Q8_0" else "BF16"
    argv += [files[0], out + ".part", base_type, str(args.threads)]
    print(f"\n  {m.repo_id}: {src} → {layout}  ({about})")
    print(f"  imatrix: {imatrix or 'none (IQ quants lose quality without one)'}")
    print(f"  output:  {out}")
    print(f"  $ {' '.join(argv)}\n")
    os.makedirs(out_dir, exist_ok=True)
    _run_user_owned(out_dir)
    # Run as root: the quantizer is usually another project's build, which the
    # service account cannot execute. The result is handed over afterwards.
    log = os.path.join(LOG_DIR, f"requant-{base}-{layout}.log")
    t0 = time.time()
    with open(log, "w") as lf:
        r = subprocess.run(argv, stdout=lf, stderr=subprocess.STDOUT, cwd=out_dir)
    if r.returncode != 0:
        _print_log_tail(log, 15)
        _die(f"llama-quantize failed ({r.returncode}); log {log}")
    with open(log, errors="replace") as f:
        sizes = [l.strip() for l in f if "quant size" in l or "model size" in l]
    print("  " + "\n  ".join(sizes))
    if args.dry_run:
        print(f"\n  Dry run only ({_fmt_secs(time.time() - t0)}).\n")
        return
    os.replace(out + ".part", out)
    _run_user_owned(out)
    _models(refresh=True)
    nm = ml.match_model(_models(), f"local/{base}")
    c = _variant_info(nm, layout)[2] if nm else None
    print(f"\n  Done in {_fmt_secs(time.time() - t0)}: {out}")
    print(f"  Strata: {'loads it' if c and c.ok else 'STILL REFUSES: ' + str(c and c.problems[:2])}")
    print(f"  Next:   strata_manager.py profiles local/{base} --init && "
          f"strata_manager.py start local/{base}\n")


def cmd_download(args):
    hf = shutil.which("hf") or "/root/.local/bin/hf"
    if not os.path.exists(hf):
        _die("the `hf` CLI is not installed (pip install -U huggingface_hub)")
    argv = [hf, "download", args.repo]
    for pat in args.include or []:
        argv += ["--include", pat]
    env = dict(os.environ, HF_HOME=DOWNLOAD_HF_HOME)
    if HF_TOKEN and not env.get("HF_TOKEN"):
        env["HF_TOKEN"] = HF_TOKEN
    print(f"\n  Into {DOWNLOAD_HF_HOME}:\n  $ {' '.join(argv)}\n")
    sys.exit(subprocess.run(argv, env=env).returncode)


# =============================================================================
# TEST / BENCHMARK
# =============================================================================

def _running_entry(name: str) -> tuple[str, dict]:
    running = _get_running()
    m = ml.match_model(_models(), name)
    key = m.repo_id if m else name
    if key not in running:
        _die(f"{key} is not running")
    return key, running[key]


def cmd_test(args):
    key, e = _running_entry(args.model)
    port = int(e["port"])
    if not _probe_ready(port, timeout=2.0):
        _die(f"server on port {port} is not ready yet")
    prompt = args.prompt or TEST_PROMPT
    print(f"\n  {key}  (served as {e.get('served')})\n  {_endpoint_url(port)}\n\n  > {prompt}\n")
    try:
        res = _stream_completion(port, e.get("served", "x"), _client_key(), prompt,
                                 args.max_tokens, BENCH_FREEZE_TIMEOUT)
    except urllib.error.HTTPError as err:
        _die(f"request failed: HTTP {err.code} {err.read().decode(errors='replace')[:200]}")
    except (urllib.error.URLError, OSError, RuntimeError) as err:
        _die(f"request failed: {err}")
    if res["reasoning"] and not res["text"].strip():
        print("  [reasoning only — the answer needs a larger --max-tokens]\n")
        print("  " + res["reasoning"].replace("\n", "\n  ").strip()[-1500:])
    else:
        if res["reasoning"]:
            print(f"  [+{len(res['reasoning'])} chars of reasoning]\n")
        print("  " + res["text"].replace("\n", "\n  ").strip())
    n = len(res["token_times"])
    steady = _steady_tps(res["token_times"], BENCH_WINDOW)
    mean = n / res["total"] if res["total"] > 0 else 0.0
    steady_s = f"{steady:.1f} tok/s" if steady else "n/a (too short)"
    print(f"\n  {n} chunks   TTFT {res['ttft']:.2f}s   steady {steady_s}   mean {mean:.1f} tok/s\n")


_HIT_RE = re.compile(r"hybrid experts: (\d+) of (\d+) batch entries on the GPU \(([\d.]+)%\)")


def _bench_prompt_text(n_tokens: int) -> str:
    """A prompt of about `n_tokens`, unique per call: a fresh nonce up front so
    Strata's prompt cache cannot serve it from an earlier run."""
    nonce = secrets.token_hex(8)
    lines = [f"Reference {nonce}. Read the following log, then answer the question at the end."]
    i = 0
    while len(lines) * 14 < n_tokens:        # ~14 tokens per line
        i += 1
        lines.append(f"[{i:05d}] node-{i % 37:02d} temp={20 + (i * 7) % 60}C load={(i * 13) % 100}% "
                     f"status={'ok' if i % 11 else 'warn'}")
    lines.append("Question: which node reported the highest load? Answer in one word.")
    return "\n".join(lines)


def _bench_prompt(port: int, model: str, n_tokens: int) -> dict:
    body = json.dumps({"model": model, "max_tokens": 1, "temperature": 0, "stream": False,
                       "messages": [{"role": "user", "content": _bench_prompt_text(n_tokens)}]}).encode()
    t0 = time.monotonic()
    with _http(f"http://127.0.0.1:{port}/v1/chat/completions", method="POST", data=body,
               api_key=_client_key(), timeout=BENCH_FREEZE_TIMEOUT * 4) as r:
        doc = json.loads(r.read())
    secs = time.monotonic() - t0
    n = int((doc.get("usage") or {}).get("prompt_tokens") or 0)
    return {"prompt_tokens": n, "secs": round(secs, 2), "pp_tps": round(n / secs, 1) if secs else 0.0}


def _host_counters() -> tuple[int, int, int]:
    """(bytes read from the block devices, busy CPU jiffies, all CPU jiffies)."""
    rd = 0
    try:
        with open("/proc/diskstats") as f:
            for line in f:
                x = line.split()
                # whole NVMe/SATA disks only: partitions, md and dm would count twice
                if re.fullmatch(r"nvme\d+n\d+|sd[a-z]+", x[2]):
                    rd += int(x[5]) * 512
        with open("/proc/stat") as f:
            c = [int(v) for v in f.readline().split()[1:]]
    except (OSError, ValueError, IndexError):
        return 0, 0, 0
    idle = c[3] + (c[4] if len(c) > 4 else 0)
    return rd, sum(c) - idle, sum(c)


def _bench_running(key: str, e: dict, runs: int, max_tokens: int, warmup: int = BENCH_WARMUP,
                   prompt_tokens: int = 0) -> dict:
    port = int(e["port"])
    out = {"model": key, "variant": e.get("variant"), "profile": e.get("profile"),
           "tiers": e.get("tiers"), "context": e.get("context"), "runs": []}
    for i in range(warmup + runs):
        c0 = _host_counters()
        res = _stream_completion(port, e.get("served", "x"), _client_key(),
                                 BENCH_PROMPT, max_tokens, BENCH_FREEZE_TIMEOUT)
        c1 = _host_counters()
        if i < warmup:
            steady = _steady_tps(res["token_times"], BENCH_WINDOW)
            print(f"    warmup {i + 1}: {len(res['token_times'])} chunks, {steady:.1f} tok/s")
            continue
        steady = _steady_tps(res["token_times"], BENCH_WINDOW)
        tt = res["token_times"]
        # the whole decode, first token to last: what a long answer actually gets
        avg = (len(tt) - 1) / (tt[-1] - tt[0]) if len(tt) > 1 and tt[-1] > tt[0] else 0.0
        secs = max(1e-6, res["total"])
        r = {"chunks": len(tt), "ttft": round(res["ttft"], 3), "steady_tps": round(steady, 2),
             "avg_tps": round(avg, 2), "stalls": res["stalls"],
             "disk_gbps": round((c1[0] - c0[0]) / secs / 1e9, 2),
             "cpu_pct": round(100 * (c1[1] - c0[1]) / max(1, c1[2] - c0[2]), 1)}
        out["runs"].append(r)
        print(f"    run {i - warmup + 1}: avg {avg:.1f} tok/s  best-5s {steady:.1f}  "
              f"TTFT {res['ttft']:.2f}s  {r['chunks']} chunks  drive {r['disk_gbps']} GB/s  "
              f"cpu {r['cpu_pct']}%")
    best = max((r["steady_tps"] for r in out["runs"]), default=0.0)
    out["best_steady_tps"] = best
    out["mean_steady_tps"] = round(sum(r["steady_tps"] for r in out["runs"]) / max(1, len(out["runs"])), 2)
    out["avg_tps"] = round(sum(r["avg_tps"] for r in out["runs"]) / max(1, len(out["runs"])), 2)
    out["ttft_s"] = round(sum(r["ttft"] for r in out["runs"]) / max(1, len(out["runs"])), 2)
    # before the prompt test: a failed prompt can end the engine
    g = _gpu_usage_split()
    out["vram_gb"] = {f"GPU{x['index']}": round(x["ours_mb"] / 1024, 1) for x in g}
    if prompt_tokens:
        try:
            out["prompt"] = _bench_prompt(port, e.get("served", "x"), prompt_tokens)
            print(f"    prompt: {out['prompt']['prompt_tokens']} tokens in {out['prompt']['secs']}s "
                  f"= {out['prompt']['pp_tps']} tok/s")
        except (urllib.error.URLError, OSError, ValueError) as err:
            print(f"    prompt test failed: {err}")
    out["placement"] = _placement_lines(key)
    h = _host_usage_split() or {}
    out["ram_used_gb"] = round(h.get("mem_used_kb", 0) / 1048576, 1)
    return out


def _engine_hit_rate(key: str) -> float | None:
    """The engine's own count of routed experts served from VRAM, as it prints
    at exit -- the expert cache's hit rate over the whole run."""
    try:
        with open(_engine_log_path(key), errors="replace") as f:
            hits = _HIT_RE.findall(f.read()[-200_000:])
    except OSError:
        return None
    return float(hits[-1][2]) if hits else None


def _vary_combos(vary: list[str]) -> list[list[str]]:
    """`--vary k=a,b --vary j=x,y` -> every combination, as --set items."""
    combos: list[list[str]] = [[]]
    for v in vary or []:
        key, sep, vals = v.partition("=")
        if not sep:
            _die(f"--vary {v!r}: expected KEY=V1,V2,...")
        # `|` separates values when a value itself holds commas
        parts = vals.split("|") if "|" in vals else vals.split(",")
        combos = [c + [f"{key}={x}"] for c in combos for x in parts]
    return combos


def cmd_benchmark(args):
    """Benchmark the running server, or start each profile / --vary combination."""
    results = []
    profiles = args.profile or []
    combos = _vary_combos(args.vary)
    if profiles or args.vary:
        m = _resolve_model(args.model)
        if m.repo_id in _get_running():
            _die(f"{m.repo_id} is running; stop it first to benchmark profiles")
        runs = [(p, c) for p in (profiles or ["default"]) for c in combos]
        for n, (prof, combo) in enumerate(runs, 1):
            label = " ".join(combo) or prof
            print(f"\n  === [{n}/{len(runs)}] profile {prof}  {' '.join(combo)} ===")
            res = None
            try:
                cmd_start(_start_namespace(model=m.repo_id, profile=prof, variant=args.variant,
                                           wait_gpu=args.wait_gpu, set=(args.set or []) + combo))
                key, e = _running_entry(m.repo_id)
                if _probe_ready(int(e["port"]), timeout=2.0):
                    res = _bench_running(key, e, args.runs, args.max_tokens, args.warmup,
                                         args.prompt_tokens)
                    res["label"], res["set"] = label, (args.set or []) + combo
            except SystemExit:
                print(f"  {label}: failed to start")
            except (urllib.error.URLError, OSError, RuntimeError) as err:
                print(f"  {label}: benchmark failed: {err}")
            finally:
                if m.repo_id in _get_running():
                    cmd_stop(argparse.Namespace(model=m.repo_id))
            if res is not None:
                res["gpu_hit_pct"] = _engine_hit_rate(m.repo_id)
                results.append(res)
    else:
        key, e = _running_entry(args.model)
        r = _bench_running(key, e, args.runs, args.max_tokens, args.warmup, args.prompt_tokens)
        r["label"] = e.get("profile")
        results.append(r)
    if not results:
        return
    print(f"\n  {'RUN':<34} {'VARIANT':<11} {'CTX':>4} {'avg':>5} {'best':>5} {'TTFT':>5} "
          f"{'pp/s':>6} {'GPU%':>5} {'drive':>6}  VRAM")
    for r in results:
        pp = (r.get("prompt") or {}).get("pp_tps")
        hit = r.get("gpu_hit_pct")
        drive = max((x.get("disk_gbps", 0) for x in r["runs"]), default=0)
        print(f"  {str(r['label'])[:34]:<34} {str(r['variant'])[:11]:<11} "
              f"{(r['context'] or 0) // 1024:>3}K {r.get('avg_tps', 0):>5.1f} {r['best_steady_tps']:>5.1f} "
              f"{r.get('ttft_s', 0):>5.1f} {pp if pp is not None else '-':>6} "
              f"{hit if hit is not None else '-':>5} {drive:>5.1f}G  "
              + " ".join(f"{k} {v}G" for k, v in r["vram_gb"].items()))
    _ensure_dirs()
    path = os.path.join(LOG_DIR, f"bench-{time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump({"when": datetime.datetime.now().isoformat(), "results": results}, f, indent=2)
    print(f"\n  Saved {path}\n")


# =============================================================================
# DOCTOR
# =============================================================================

def cmd_doctor(args):
    ok_all = True

    def chk(ok: bool, what: str, fix: str = ""):
        nonlocal ok_all
        ok_all &= ok
        print(f"  {'✓' if ok else '✗'} {what}" + ("" if ok or not fix else f"\n      → {fix}"))

    print()
    try:
        pwd.getpwnam(RUN_USER)
        chk(True, f"service account {RUN_USER}")
    except KeyError:
        chk(False, f"service account {RUN_USER}",
            f"useradd -r -d {RUN_HOME} -s /usr/bin/nologin -U {RUN_USER}")
    chk(os.path.isfile(STRATA_ENGINE), f"engine {STRATA_ENGINE}",
        "build it (README: Building the engine for Volta)")
    if os.path.isfile(STRATA_ENGINE):
        with open(STRATA_ENGINE, "rb") as f:
            blob = f.read()
        chk(b"STRATA_Q36_PEER_GPU" in blob,
            "engine carries the expert-tier patch (peer GPU + expert file)",
            "apply patches/strata-q36-expert-tiers.patch and rebuild; without it the "
            "peer/file profiles fall back to upstream placement")
    chk(os.path.isfile(os.path.join(STRATA_SRC, "serve", "server.py")), f"Strata source {STRATA_SRC}",
        f"git clone https://github.com/Niko1221/Strata.git {STRATA_SRC}")
    r = subprocess.run([STRATA_PYTHON, "-c", "import regex, numpy, jinja2, yaml"],
                       capture_output=True) if os.path.exists(STRATA_PYTHON) else None
    chk(bool(r and r.returncode == 0), f"python {STRATA_PYTHON} with regex/numpy/jinja2/yaml",
        f"python -m venv --system-site-packages {os.path.dirname(os.path.dirname(STRATA_PYTHON))} "
        "&& pip install regex")
    chk(os.path.isdir(GGUF_PY), f"gguf-py {GGUF_PY} (tokenizer unpacking)")
    for home in HF_HOMES:
        hub = os.path.join(home, "hub")
        r = subprocess.run(["runuser", "-u", RUN_USER, "--", "test", "-x", hub],
                           capture_output=True)
        chk(r.returncode == 0, f"{RUN_USER} can read {hub}",
            f"setfacl -m u:{RUN_USER}:x <each parent dir that is 700> (read-only traverse)")
    chk(os.path.exists(QUANTIZE_BIN), f"llama-quantize {QUANTIZE_BIN} (for requant)")
    gpus = _gpus(refresh=True)
    chk(bool(gpus), f"{len(gpus)} GPU(s): " + ", ".join(g["name"] for g in gpus))
    if len(gpus) > 1:
        try:
            topo = subprocess.run(["nvidia-smi", "topo", "-p2p", "r"], capture_output=True,
                                  text=True, timeout=6).stdout
            p2p = "OK" in topo
        except (subprocess.SubprocessError, OSError):
            p2p = False
        chk(p2p, "peer-to-peer reads between GPUs (the peer expert tier)")
    for d in (PROFILE_DIR, PACK_DIR, EXPERT_CACHE_DIR, LOG_DIR):
        free = shutil.disk_usage(d).free / sp.GIB if os.path.isdir(d) else 0
        chk(os.path.isdir(d), f"{d}  ({free:.0f}G free)")
    busy = [p for p in PORT_POOL if not _port_free(p) and p not in
            {int(e['port']) for e in _get_running().values()}]
    chk(not busy, f"ports {PORT_POOL_LABEL} free", f"held by others: {busy}")
    print(f"\n  {'All good.' if ok_all else 'Some checks failed.'}\n")


# =============================================================================
# TUI
# =============================================================================

def _tui_pick_model(stdscr, *, only_running=False, title="Select model",
                    only_ok=False):
    import curses
    running = _get_running()
    if only_running:
        names = sorted(running)
        if not names:
            tui.pause(stdscr, "Nothing running. Press Enter ...")
            return None
        items = [(f"{n}   port {running[n]['port']}  [{running[n].get('variant')} · "
                  f"{running[n].get('profile')} · {running[n].get('tiers')}]", 0) for n in names]
    else:
        models = [m for m in _models(refresh=True) if m.is_gguf and not m.is_empty]
        rows = []
        for m in models:
            oks = [v for v in m.variant_names() if _variant_info(m, v)[2].ok]
            arch = next((_variant_info(m, v)[2].arch for v in m.variant_names()
                         if _variant_info(m, v)[1]), "")
            if arch not in ml.STRATA_ARCHES:
                continue
            if only_ok and not oks:
                continue
            rows.append((m, oks))
        if not rows:
            tui.pause(stdscr, "No Strata-compatible models found. Enter ...")
            return None
        names = [m.repo_id for m, _ in rows]
        items = []
        for m, oks in rows:
            live = m.repo_id in running
            tag = (f"{len(oks)} loadable" if oks else "needs requant")
            label = f"{'* ' if live else '  '}{m.repo_id}   {tag}"
            attr = (curses.color_pair(_C_GREEN) if live else
                    0 if oks else curses.color_pair(_C_DIM))
            items.append((label, attr))
    idx = tui.select(stdscr, title, items)
    return names[idx] if idx >= 0 else None


def _tui_act_start(stdscr):
    import curses
    name = _tui_pick_model(stdscr, title="Start which model?", only_ok=True)
    if not name:
        return
    m = _resolve_model(name)
    oks = [v for v in m.variant_names() if _variant_info(m, v)[2].ok]
    variant = oks[0]
    if len(oks) > 1:
        best = _best_variant(m)
        items = [(f"{v:<16} {ml.human_size(m.variants[v]):>7}"
                  + ("   (suggested)" if v == best else ""), 0) for v in oks]
        i = tui.select(stdscr, f"{name}: which quant?", items, start=oks.index(best))
        if i < 0:
            return
        variant = oks[i]
    profiles, source = _profiles_for(m, variant)
    names = list(profiles)
    items, header = [], [(f"profiles from {source}", curses.A_DIM)]
    for pn in names:
        p = profiles[pn]
        _f, tab, c = _variant_info(m, variant)
        plan = _plan_for(tab, c, sp.Profile(**{**p.__dict__, "variant": variant}))
        items.append((f"{pn:<12} ctx {p.context // 1024:>4}K  {p.tiers():<14} "
                      f"{plan.summary()[:70]}", 0))
    i = tui.select(stdscr, f"{name} [{variant}]: which profile?", items, header=header)
    if i < 0:
        return
    ns = _start_namespace(model=name, variant=variant, profile=names[i], wait_gpu=300)
    tui.run_cmd(stdscr, cmd_start, ns)


def _tui_act_stop(stdscr):
    name = _tui_pick_model(stdscr, only_running=True, title="Stop which server?")
    if name:
        tui.run_cmd(stdscr, cmd_stop, argparse.Namespace(model=name))


def _tui_act_check(stdscr):
    name = _tui_pick_model(stdscr, title="Check which model?")
    if name:
        tui.run_cmd(stdscr, cmd_check, argparse.Namespace(model=name, variant=None))


def _tui_act_profiles(stdscr):
    name = _tui_pick_model(stdscr, title="Profiles for which model?", only_ok=True)
    if not name:
        return
    m = _resolve_model(name)
    path = sp.profile_path(PROFILE_DIR, _safe_name(m.repo_id))
    if not os.path.exists(path) and tui.confirm(
            stdscr, "Write the auto profiles to a profiles.toml to edit?", default=True,
            explain=[path]):
        tui.run_cmd(stdscr, cmd_profiles, argparse.Namespace(
            model=name, variant=None, init=True, force=False, edit=False))
        return
    tui.run_cmd(stdscr, cmd_profiles, argparse.Namespace(
        model=name, variant=None, init=False, force=False, edit=False))


def _tui_act_test(stdscr):
    name = _tui_pick_model(stdscr, only_running=True, title="Test which server?")
    if name:
        tui.run_cmd(stdscr, cmd_test, argparse.Namespace(model=name, prompt=None, max_tokens=600))


def _tui_act_benchmark(stdscr):
    running = _get_running()
    if running:
        name = _tui_pick_model(stdscr, only_running=True, title="Benchmark which server?")
        if name:
            tui.run_cmd(stdscr, cmd_benchmark, argparse.Namespace(
                model=name, profile=None, variant=None, runs=BENCH_RUNS, set=None, vary=None,
                warmup=BENCH_WARMUP, prompt_tokens=4000, max_tokens=BENCH_MAX_TOKENS, wait_gpu=0))
        return
    name = _tui_pick_model(stdscr, title="Benchmark which model's profiles?", only_ok=True)
    if not name:
        return
    m = _resolve_model(name)
    profiles, _src = _profiles_for(m)
    names = list(profiles)
    picks = tui.select(stdscr, "Space to pick profiles, Enter to run",
                       [(f"{n:<12} {profiles[n].tiers()}  ctx {profiles[n].context // 1024}K", 0)
                        for n in names], multi=True)
    if picks:
        tui.run_cmd(stdscr, cmd_benchmark, argparse.Namespace(
            model=name, profile=[names[i] for i in picks], variant=None, set=None, vary=None,
            warmup=BENCH_WARMUP, prompt_tokens=4000, runs=BENCH_RUNS,
            max_tokens=BENCH_MAX_TOKENS, wait_gpu=300))


def _tui_act_requant(stdscr):
    name = _tui_pick_model(stdscr, title="Re-quantise which model?")
    if not name:
        return
    lays = list(REQUANT_LAYOUTS)
    i = tui.select(stdscr, "Expert layout", [(f"{k:<10} {REQUANT_LAYOUTS[k][2]}", 0) for k in lays])
    if i < 0:
        return
    dry = tui.confirm(stdscr, "Dry run first (sizes only, a minute)?", default=True)
    tui.run_cmd(stdscr, cmd_requant, argparse.Namespace(
        model=name, layout=lays[i], source=None, imatrix=None,
        threads=max(1, (os.cpu_count() or 8) - 4), dry_run=dry, force=False))


def _tui_act_logs(stdscr):
    name = _tui_pick_model(stdscr, only_running=True, title="Logs for which server?")
    if not name:
        return
    which = tui.select(stdscr, "Which log?", [("server (requests, load)", 0),
                                               ("engine (expert placement, kernels)", 0)])
    if which >= 0:
        path = _engine_log_path(name) if which else _log_path(name)
        tui.shell_out(stdscr, ["less", "+G", path], pause_after=False)


def _tui_main(stdscr):
    import curses

    curses.curs_set(0)
    stdscr.keypad(True)
    tui.init_colors()
    if tui.too_small(stdscr, min_h=10, min_w=50):
        curses.endwin()
        print("Terminal too small (need at least 50x10).")
        print("Use CLI commands instead: python strata_manager.py --help")
        return

    MENU_ACTIONS = [
        ("Start Model",        _tui_act_start),
        ("Stop Model",         _tui_act_stop),
        ("Status",             lambda s: tui.run_cmd(s, cmd_status, None)),
        ("List Models",        lambda s: tui.run_cmd(s, cmd_list, argparse.Namespace(all=False))),
        ("Check Model",        _tui_act_check),
        ("Profiles",           _tui_act_profiles),
        ("Test Model",         _tui_act_test),
        ("Benchmark",          _tui_act_benchmark),
        ("Re-quantise",        _tui_act_requant),
        ("View Logs",          _tui_act_logs),
        ("Environment Check",  lambda s: tui.run_cmd(s, cmd_doctor, None)),
        ("Quit",               None),
    ]
    refresh_ms = 5000

    def _build_header():
        running = _get_running()
        header = []
        ts = time.strftime("%H:%M:%S")
        if running:
            n_ready = sum(1 for e in running.values() if _probe_ready(int(e["port"])))
            header.append((f"Running: {len(running)} model(s), {n_ready} ready"
                           f"     ⏱ {ts} · refresh {refresh_ms // 1000}s",
                           curses.A_BOLD | curses.color_pair(_C_GREEN)))
            for name, e in sorted(running.items(), key=lambda x: x[1]["port"]):
                ready = _probe_ready(int(e["port"]))
                dattr = curses.color_pair(_C_GREEN if ready else _C_CYAN) | curses.A_BOLD
                live = _status_live(int(e["port"])) if ready else None
                rate = (f"{live.get('tokens_per_s', 0):.0f} tok/s"
                        if live and live.get("busy") else "")
                header.append([
                    ("  ", 0), ("●", dattr),
                    (f" {name.split('/')[-1][:30]:<30} ", 0),
                    (f"{str(e.get('variant'))[:12]:<12} ", curses.color_pair(_C_CYAN)),
                    (f":{e['port']} ", curses.color_pair(_C_CYAN)),
                    (f"{'rdy' if ready else 'load'} ", dattr),
                    (f"{e.get('profile')} · {e.get('tiers')} · {e.get('context', 0) // 1024}K  ",
                     curses.color_pair(_C_DIM)),
                    (rate, curses.color_pair(_C_GREEN)),
                ])
                place = _placement_lines(name)
                if place:
                    header.append((f"      {place[-1][:110]}", curses.color_pair(_C_DIM)))
        else:
            header.append((f"Running: none     ⏱ {ts} · refresh {refresh_ms // 1000}s",
                           curses.A_DIM))
        header.append(("", 0))
        gsplit = _gpu_usage_split()
        if gsplit:
            header.append(("Host (live, actual): memory · compute · temperature · power",
                           curses.A_BOLD))
            for g in gsplit:
                header.append(_gpu_bar_line(g))
        else:
            header.append(("GPUs: nvidia-smi unavailable", curses.A_DIM))
        host = _host_usage_split()
        if host:
            header.append(_cpu_bar_line(host))
            header.append(_mem_bar_line(host))
        header.append([
            ("    ", 0),
            ("█", curses.color_pair(_C_GREEN)), (" strata   ", curses.color_pair(_C_DIM)),
            ("█", curses.color_pair(_C_YELLOW)), (" other   ", curses.color_pair(_C_DIM)),
            ("░", curses.color_pair(_C_DIM)), (" free", curses.color_pair(_C_DIM)),
        ])
        return header

    last = 0
    while True:
        header = _build_header()
        menu_items = [(label, 0) for label, _ in MENU_ACTIONS]
        menu_items[-1] = ("Quit", curses.A_DIM)

        def _refresh():
            return _build_header(), menu_items

        idx = tui.select(stdscr, "Strata Service Manager", menu_items, header=header,
                         refresh_cb=_refresh, refresh_ms=refresh_ms, start=last)
        if idx == -1 or idx == len(MENU_ACTIONS) - 1:
            break
        last = idx
        action = MENU_ACTIONS[idx][1]
        if action:
            action(stdscr)


# =============================================================================
# CLI
# =============================================================================

def main():
    p = argparse.ArgumentParser(
        description="Strata service manager — serve, check, re-quantise, benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Servers run as the {RUN_USER!r} user; this manager must run as root.
Run with no arguments for the interactive TUI.

The API lives on ports {PORT_POOL_LABEL} (at most {MAX_INSTANCES} servers).
Models: {', '.join(HF_HOMES)} and {MODELS_DIR}.
""")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("list", help="models and whether Strata can load them")
    s.add_argument("--all", action="store_true", help="include architectures Strata has no path for")
    s.set_defaults(fn=cmd_list)

    s = sub.add_parser("check", help="a model's expert types, sizes and tier plan")
    s.add_argument("model")
    s.add_argument("--variant")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("profiles", help="show, write (--init) or edit a model's profiles")
    s.add_argument("model")
    s.add_argument("--variant")
    s.add_argument("--init", action="store_true", help="write profiles.toml from the auto profiles")
    s.add_argument("--force", action="store_true")
    s.add_argument("--edit", action="store_true", help="open profiles.toml in $EDITOR")
    s.set_defaults(fn=cmd_profiles)

    s = sub.add_parser("start", help="start a model")
    s.add_argument("model")
    s.add_argument("--profile", help="profile name (default: default)")
    s.add_argument("--variant", help="quant, e.g. ST-IQ3X4")
    s.add_argument("--port", type=int)
    s.add_argument("--context", type=int)
    s.add_argument("--mtp", type=int, help="MTP draft tokens, 0 = off")
    s.add_argument("--parallel", type=int)
    s.add_argument("--gpu", help="main GPU (nvidia-smi number)")
    s.add_argument("--peer-gpu", help="second GPU for experts, or off")
    s.add_argument("--offload", action=argparse.BooleanOptionalAction, default=None,
                   help="experts that do not fit VRAM go to RAM / NVMe (hybrid, VRAM as the expert cache)")
    s.add_argument("--expert-vram", type=float, help="GiB of experts on the main GPU")
    s.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a profile field, env.NAME or arg.--flag (repeatable)")
    s.add_argument("--dry-run", action="store_true", help="print the plan and command only")
    s.add_argument("--no-wait", action="store_true")
    s.add_argument("--timeout", type=int, help=f"readiness wait (default {LOAD_TIMEOUT_SEC}s)")
    s.add_argument("--wait-gpu", type=int, default=0, metavar="SECONDS",
                   help="wait this long for other processes to release the GPUs")
    s.add_argument("--force", action="store_true", help="load even if the GPUs are busy or the plan does not fit")
    s.set_defaults(fn=cmd_start)

    s = sub.add_parser("stop", help="stop a model")
    s.add_argument("model")
    s.set_defaults(fn=cmd_stop)
    s = sub.add_parser("stop-all", help="stop every model")
    s.set_defaults(fn=cmd_stop_all)
    s = sub.add_parser("restart", help="restart with the same (or new) profile")
    s.add_argument("model")
    s.add_argument("--profile")
    s.add_argument("--variant")
    s.add_argument("--port", type=int)
    s.set_defaults(fn=cmd_restart)
    s = sub.add_parser("status", help="running servers, placement and VRAM")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("logs", help="a server's log")
    s.add_argument("model")
    s.add_argument("-n", "--lines", type=int, default=40)
    s.add_argument("-f", "--follow", action="store_true")
    s.add_argument("--engine", action="store_true", help="the engine's log instead of the server's")
    s.set_defaults(fn=cmd_logs)

    s = sub.add_parser("test", help="one streamed request with timing")
    s.add_argument("model")
    s.add_argument("--prompt")
    s.add_argument("--max-tokens", type=int, default=600)
    s.set_defaults(fn=cmd_test)

    s = sub.add_parser("benchmark", help="tok/s of the running server, or of each --profile / --vary combination")
    s.add_argument("model")
    s.add_argument("--profile", action="append", help="start, measure and stop this profile (repeatable)")
    s.add_argument("--variant")
    s.add_argument("--set", action="append", metavar="KEY=VALUE", help="override for every run (repeatable)")
    s.add_argument("--vary", action="append", metavar="KEY=V1,V2",
                   help="sweep: one run per combination of all --vary values (| splits values holding commas)")
    s.add_argument("--warmup", type=int, default=BENCH_WARMUP)
    s.add_argument("--prompt-tokens", type=int, default=0, help="also time a prompt this long (prompt processing)")
    s.add_argument("--runs", type=int, default=BENCH_RUNS)
    s.add_argument("--max-tokens", type=int, default=BENCH_MAX_TOKENS)
    s.add_argument("--wait-gpu", type=int, default=300)
    s.set_defaults(fn=cmd_benchmark)

    s = sub.add_parser("requant", help="make a Strata-loadable quant from Q8_0/BF16")
    s.add_argument("model")
    s.add_argument("--layout", default="ST-IQ3X4", help=", ".join(REQUANT_LAYOUTS))
    s.add_argument("--source", help="quant to read (default: BF16, else Q8_0)")
    s.add_argument("--imatrix", help="importance matrix (default: the repo's imatrix file)")
    s.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 8) - 4))
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_requant)

    s = sub.add_parser("download", help="hf download into Strata's cache")
    s.add_argument("repo")
    s.add_argument("--include", action="append", help="file pattern (repeatable)")
    s.set_defaults(fn=cmd_download)

    s = sub.add_parser("doctor", help="check the install")
    s.set_defaults(fn=cmd_doctor)

    args = p.parse_args()
    if os.geteuid() != 0:
        _die("run as root (servers are started as the service account)")
    if not args.cmd:
        tui.launch(_tui_main)
        return
    args.fn(args)


if __name__ == "__main__":
    main()
