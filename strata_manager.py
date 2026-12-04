#!/usr/bin/env python3
"""
strata_manager.py -- control plane for the Strata model servers on this box.

The servers themselves are run by strata_router.py, a systemd service
(`strata-router`, user `strata`) that owns every public port and decides which
model holds the GPUs. This tool is its client and its installer: it writes the
model registry, installs, updates and restarts the service, switches models
and profiles, pins a model, puts the GPUs on hold, saves and restores groups
(one of which starts at boot), manages the clients' API keys, tests and
benchmarks, follows logs, and shows a live TUI of the GPUs, the host and the
token counts.

    python strata_manager.py                      # TUI
    python strata_manager.py status
    python strata_manager.py load glm             # swap a model onto the GPUs now
    python strata_manager.py restart deepseek --profile full
    python strata_manager.py keepalive flashnext  # never unload / swap it out
    python strata_manager.py hold --for 2h        # give the GPUs to something else
    python strata_manager.py update --install     # pull the code, test it, reinstall the router

The models, their ports and engines live in the registry (models.json under
STRATA_MGR_DIR), not in this code. Run as root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pwd
import re
import shlex
import statistics
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import NoReturn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strata_registry as sr  # noqa: E402
import strata_engines as se  # noqa: E402
import tui_lib as tui  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_DIR = os.environ.get("STRATA_MGR_INSTALL_DIR", "/usr/local/lib/strata-manager")
INSTALL_FILES = ("strata_router.py", "strata_registry.py")
UNIT_NAME = "strata-router.service"
UNIT_FILE = f"/etc/systemd/system/{UNIT_NAME}"
API_TESTER = os.path.join(HERE, "api_tester.sh")
API_TESTER_CFG = os.path.join(HERE, ".api_tester.json")

TEST_PROMPT = "Briefly explain what a buffer overflow is."
# The lab benches' prompts and settings (temperature 0, thinking off), so the numbers compare with
# the engines' own lab benchmark scripts.
BENCH_PROMPTS = {
    "code": "Write a Python module implementing an LRU cache with TTL expiry, thread safety, and a decorator form. "
            "Include type hints and docstrings.",
    "chat": "Explain, in a few paragraphs, why the sky looks blue at noon and red at sunset.",
    "agent": "You are refactoring a repo. List step by step the shell commands and file edits you would make to "
             "rename the package `foo_utils` to `foo_core` across a Python project with tests, CI config and docs.",
}
NO_THINK = {"temperature": 0, "reasoning_effort": "none",
            "chat_template_kwargs": {"thinking_mode": "chat", "enable_thinking": False}}
BENCH_RUNS, BENCH_WARMUP, BENCH_MAX_TOKENS, BENCH_WINDOW = 2, 1, 400, 5.0
STEADY_MIN_TOKENS, STEADY_MIN_SPAN = 16, 0.25

_C_GREEN, _C_YELLOW, _C_DIM, _C_CYAN, _C_RED = tui.C_GREEN, tui.C_YELLOW, tui.C_DIM, tui.C_CYAN, tui.C_RED
_ANSI = {_C_GREEN: "32", _C_YELLOW: "33;1", _C_DIM: "2", _C_CYAN: "36", _C_RED: "31;1"}


def _c(text: str, col: int) -> str:
    """Text in a TUI colour on a terminal, plain otherwise."""
    return f"\033[{_ANSI[col]}m{text}\033[0m" if col in _ANSI and sys.stdout.isatty() else text


# =============================================================================
# SMALL HELPERS
# =============================================================================
def _die(msg: str, code: int = 1) -> NoReturn:
    print(f"  Error: {msg}")
    sys.exit(code)


def _fmt_secs(s) -> str:
    if s is None:
        return "-"
    s = int(s)
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{sec:02d}s" if m else f"{sec}s")


def _fmt_tokens(n: int) -> str:
    n = int(n or 0)
    for div, suf in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if n >= div:
            v = n / div
            return f"{v:.1f}{suf}" if v < 100 else f"{v:.0f}{suf}"
    return str(n)


def _parse_duration(s: str) -> int:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", s or "")
    if not m:
        _die(f"bad duration {s!r} (e.g. 90m, 2h, 3600)")
    return int(float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)])


def _reg() -> dict:
    try:
        return sr.load_registry()
    except sr.RegistryError as e:
        _die(str(e))


def _model_key(reg: dict, name: str) -> str:
    key = sr.find_model(reg, name)
    if key is None:
        _die(f"no model {name!r}; known: {', '.join(reg['models'])}")
    return key


def _chown_run_user(path: str) -> None:
    try:
        pw = pwd.getpwnam(sr.RUN_USER)
    except KeyError:
        return
    if os.path.islink(path) or not os.path.isdir(path):
        try:
            os.lchown(path, pw.pw_uid, pw.pw_gid)
        except OSError:
            pass
        return
    # fwalk + dir fds: the service account owns these folders, so a path walk could be raced with a symlink
    # into /etc; chown relative to the open folder never leaves it.
    for _root, dirs, files, rootfd in os.fwalk(path, follow_symlinks=False):
        try:
            os.chown(rootfd, pw.pw_uid, pw.pw_gid)
        except OSError:
            pass
        for n in dirs + files:
            try:
                os.chown(n, pw.pw_uid, pw.pw_gid, dir_fd=rootfd, follow_symlinks=False)
            except OSError:
                pass


def _save_registry(reg: dict) -> None:
    sr.save_registry(reg)
    _chown_run_user(sr.REGISTRY_FILE)


# =============================================================================
# ROUTER CLIENT
# =============================================================================
def _router_port(reg: dict | None = None) -> int:
    try:
        reg = reg or sr.load_registry()
        return int(sr.router_settings(reg)["port"])
    except sr.RegistryError:
        return sr.ROUTER_DEFAULTS["port"]


def _status(timeout: float = 4.0) -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{_router_port()}/router/status", timeout=timeout) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return None


def _token() -> str:
    try:
        with open(sr.CONTROL_TOKEN_FILE) as f:
            return f.read().strip()
    except OSError:
        return ""


def _key_required(reg: dict | None = None) -> bool:
    try:
        return bool(sr.router_settings(reg or _reg())["require_api_key"])
    except (sr.RegistryError, SystemExit):
        return True


def _api_headers() -> dict:
    """The client API key for the public ports (root reads api.key)."""
    keys = sr.load_api_keys()
    return {"Authorization": f"Bearer {keys[0]['key']}"} if keys else {}


def _ctl(op: str, timeout: float = 3700, **body) -> dict:
    """A control request to the router; dies with its message on an error."""
    req = urllib.request.Request(f"http://127.0.0.1:{_router_port()}/router/{op}",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Strata-Control": _token()})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            doc = json.loads(e.read() or b"{}")
            msg = (doc.get("error") or {}).get("message") or doc
        except ValueError:
            msg = e.reason
        _die(f"router: {msg}")
    except OSError as e:
        _die(f"the router is not answering on :{_router_port()} ({e}). "
             f"`strata_manager.py router status` / `router install`")


def _need_router() -> dict:
    st = _status()
    if st is None:
        _die(f"the router is not running (systemctl status {UNIT_NAME}; "
             "`strata_manager.py router install` sets it up)")
    return st


# =============================================================================
# HOST BARS (GPU / CPU / RAM) -- carried over from the Unsloth manager
# =============================================================================
def _smi_num(s: str):
    try:
        return float(s)
    except ValueError:
        return None


def _query_gpus() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,"
                              "temperature.gpu,power.draw,power.limit", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=6).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 8:
            continue
        try:
            gpus.append({"index": int(p[0]), "name": p[1], "total_mb": int(p[2]), "used_mb": int(p[3]),
                         "util_pct": _smi_num(p[4]), "temp_c": _smi_num(p[5]), "power_w": _smi_num(p[6]),
                         "power_limit_w": _smi_num(p[7])})
        except ValueError:
            continue
    return gpus


def _router_pid() -> int:
    try:
        out = subprocess.run(["systemctl", "show", "-p", "MainPID", "--value", UNIT_NAME],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out or 0)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def _our_pids() -> set[int]:
    """The router and everything under it, plus anything else the strata account runs."""
    try:
        uid = pwd.getpwnam(sr.RUN_USER).pw_uid
    except KeyError:
        uid = -1
    pids = set()
    for e in os.listdir("/proc"):
        if e.isdigit():
            try:
                if os.stat(f"/proc/{e}").st_uid == uid:
                    pids.add(int(e))
            except OSError:
                pass
    return pids


def _gpu_usage_split() -> list[dict]:
    gpus = _query_gpus()
    if not gpus:
        return []
    ours = _our_pids()
    per = {g["index"]: 0 for g in gpus}
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=6).stdout
        uu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=6).stdout
    except (subprocess.SubprocessError, OSError):
        apps = uu = ""
    u2i = {}
    for line in uu.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 2 and p[0].isdigit():
            u2i[p[1]] = int(p[0])
    for line in apps.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 3 or u2i.get(p[0]) is None:
            continue
        try:
            pid, mb = int(p[1]), int(p[2])
        except ValueError:
            continue
        if pid in ours:
            per[u2i[p[0]]] += mb
    return [{**g, "ours_mb": min(per.get(g["index"], 0), g["used_mb"]),
             "other_mb": max(0, g["used_mb"] - min(per.get(g["index"], 0), g["used_mb"]))} for g in gpus]


def _read_kb_fields(path: str) -> dict[str, int]:
    out = {}
    with open(path) as f:
        for line in f:
            k, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                out[k] = int(parts[0])
    return out


def _cpu_temp_c(root: str = "/sys/class/hwmon"):
    best = None
    try:
        chips = os.listdir(root)
    except OSError:
        return None
    for chip in chips:
        d = os.path.join(root, chip)
        try:
            with open(os.path.join(d, "name")) as f:
                if f.read().strip() not in ("k10temp", "zenpower", "coretemp", "cpu_thermal", "soc_thermal"):
                    continue
            names = os.listdir(d)
        except OSError:
            continue
        temps = {}
        for n in names:
            if n.startswith("temp") and n.endswith("_input"):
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
        if temps:
            pkg = [c for k, c in temps.items() if k.startswith("Package id")]
            c = temps.get("Tdie") or temps.get("Tctl") or (max(pkg) if pkg else max(temps.values()))
            best = c if best is None else max(best, c)
    return best


_CPU_NAME = None


def _cpu_name() -> str:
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
        _CPU_NAME = " ".join(re.sub(r"\((R|TM|tm)\)|\bCPU\b|\bProcessor\b|\d+-Core|@.*", "", name).split())
    return _CPU_NAME


_CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
_CPU_PREV = None


def _cpu_sample(pids: set[int]) -> dict:
    with open("/proc/stat") as f:
        vals = [int(v) for v in f.readline().split()[1:]]
    total, idle = sum(vals[:8]), vals[3] + (vals[4] if len(vals) > 4 else 0)
    with open("/proc/uptime") as f:
        at = float(f.read().split()[0]) * _CLK_TCK
    procs = {}
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat") as f:
                fields = f.read().rpartition(")")[2].split()
            status = _read_kb_fields(f"/proc/{pid}/status")
            procs[pid] = (int(fields[11]) + int(fields[12]), int(fields[19]),
                          status.get("RssAnon", 0) + status.get("RssShmem", 0), status.get("VmSwap", 0))
        except (OSError, ValueError, IndexError):
            continue
    return {"busy": total - idle, "total": total, "at": at, "procs": procs, "mono": time.monotonic()}


def _host_usage_split() -> dict | None:
    global _CPU_PREV
    try:
        pids = _our_pids()
        prev = _CPU_PREV
        if prev is None or time.monotonic() - prev["mono"] > 30:
            prev = _cpu_sample(pids)
            time.sleep(0.25)
        cur = _cpu_sample(pids)
        _CPU_PREV = cur
        mem = _read_kb_fields("/proc/meminfo")
    except (OSError, ValueError, IndexError):
        return None
    span = cur["total"] - prev["total"]
    busy = ours = None
    if span > 0:
        o = 0
        for pid, (ticks, start, _, _) in cur["procs"].items():
            was = prev["procs"].get(pid)
            if was and was[1] == start:
                o += max(0, ticks - was[0])
            elif start >= prev["at"]:
                o += ticks
        busy = 100 * max(0, cur["busy"] - prev["busy"]) / span
        ours = min(busy, 100 * o / span)
    used = mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)
    sused = mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)
    return {"cpu_pct": busy, "cpu_ours_pct": ours, "cpu_temp_c": _cpu_temp_c(), "cpu_threads": os.cpu_count() or 0,
            "cpu_name": _cpu_name(), "mem_total_kb": mem.get("MemTotal", 0), "mem_used_kb": used,
            "mem_ours_kb": min(sum(p[2] for p in cur["procs"].values()), used),
            "swap_total_kb": mem.get("SwapTotal", 0), "swap_used_kb": sused,
            "swap_ours_kb": min(sum(p[3] for p in cur["procs"].values()), sused)}


def _fmt_kb(kb: int) -> str:
    g = kb / 1048576
    return f"{g:.1f}" if g < 10 else f"{g:.0f}"


def _stacked_bar(segvals, total, width=20):
    if total <= 0:
        return [("░" * width, _C_DIM)]
    out, used = [], 0
    for val, attr in segvals:
        n = min(int(round(width * max(0, val) / total)), width - used)
        if n > 0:
            out.append(("█" * n, attr))
            used += n
    if used < width:
        out.append(("░" * (width - used), _C_DIM))
    return out


def _level_color(pct):
    return _C_GREEN if pct < 50 else _C_YELLOW if pct < 80 else _C_RED


def _meter(pct, width=8):
    if pct is None:
        return [("·" * width, _C_DIM)]
    filled = int(round(width * max(0.0, min(100.0, pct)) / 100))
    out = []
    for i in range(width):
        key = _level_color(100 * (i + 0.5) / width) if i < filled else _C_DIM
        ch = "■" if i < filled else "·"
        if out and out[-1][1] == key:
            out[-1] = (out[-1][0] + ch, key)
        else:
            out.append((ch, key))
    return out


def _temp_color(c):
    return _C_GREEN if c < 70 else _C_YELLOW if c < 85 else _C_RED


def _gpu_bar_line(g, width=20):
    import curses
    dim = curses.color_pair(_C_DIM)
    line = [("  ", 0), (f"GPU{g['index']} ", curses.A_BOLD), ("[", dim)]
    for text, attr in _stacked_bar([(g["ours_mb"], _C_GREEN), (g["other_mb"], _C_YELLOW)], g["total_mb"], width):
        line.append((text, curses.color_pair(attr)))
    line += [("] ", dim), (f"{g['used_mb'] // 1024}/{g['total_mb'] // 1024}G".ljust(7), dim), ("  use ", dim)]
    util = g.get("util_pct")
    for text, key in _meter(util):
        line.append((text, curses.color_pair(key)))
    line.append(((f" {util:.0f}%" if util is not None else " -").ljust(5),
                 curses.color_pair(_level_color(util)) if util else dim))
    temp = g.get("temp_c")
    line.append(((f" {temp:.0f}°C" if temp is not None else " -").ljust(6),
                 curses.color_pair(_temp_color(temp)) if temp is not None else dim))
    power, limit = g.get("power_w"), g.get("power_limit_w")
    line.append(("  pwr ", dim))
    ppct = 100 * power / limit if power is not None and limit else None
    for text, key in _meter(ppct):
        line.append((text, curses.color_pair(key)))
    watts = " -" if power is None else (f" {power:.0f}/{limit:.0f}W" if limit else f" {power:.0f}W")
    line.append((watts.ljust(10), curses.color_pair(_level_color(ppct)) if ppct is not None else dim))
    line.append((" " + g["name"][:22], dim))
    return line


def _split_bar(label, ours, used, total, width=20):
    import curses
    dim = curses.color_pair(_C_DIM)
    line = [(f"{label:<5}", curses.A_BOLD), ("[", dim)]
    for text, attr in _stacked_bar([(ours, _C_GREEN), (max(0, used - ours), _C_YELLOW)], total, width):
        line.append((text, curses.color_pair(attr)))
    line.append(("] ", dim))
    return line


def _cpu_bar_line(h, width=20):
    import curses
    dim = curses.color_pair(_C_DIM)
    pct, ours = h["cpu_pct"], h["cpu_ours_pct"]
    line = [("  ", 0)] + _split_bar("CPU", ours or 0, pct or 0, 100, width)
    line.append(((f"{pct:.0f}%" if pct is not None else "-").ljust(7),
                 curses.color_pair(_level_color(pct)) if pct is not None else dim))
    temp = h["cpu_temp_c"]
    line.append(((f"  {temp:.0f}°C" if temp is not None else "  -").ljust(8),
                 curses.color_pair(_temp_color(temp)) if temp is not None else dim))
    line.append((f"  {h['cpu_threads']} threads  {h['cpu_name'][:30]}", dim))
    return line


def _mem_bar_line(h, width=20):
    import curses
    dim = curses.color_pair(_C_DIM)
    tot, used = h["mem_total_kb"], h["mem_used_kb"]
    line = [("  ", 0)] + _split_bar("RAM", h["mem_ours_kb"], used, tot, width)
    line.append((f"{_fmt_kb(used)}/{_fmt_kb(tot)}G".ljust(9), dim))
    if h["swap_total_kb"]:
        line += [(" ", 0)] + _split_bar("Swap", h["swap_ours_kb"], h["swap_used_kb"], h["swap_total_kb"], width)
        line.append((f"{_fmt_kb(h['swap_used_kb'])}/{_fmt_kb(h['swap_total_kb'])}G", dim))
    return line


# =============================================================================
# INIT / INSTALL
# =============================================================================
def cmd_init(args):
    """Write a starting registry (the shipped example, or --from FILE) and a boot group."""
    src = os.path.abspath(args.from_file) if args.from_file else sr.EXAMPLE_REGISTRY
    if os.path.exists(sr.REGISTRY_FILE) and not args.force:
        _die(f"{sr.REGISTRY_FILE} exists (--force rewrites it; base configs already there are kept unless "
             "--force-configs)")
    try:
        reg = sr.default_registry(src)
    except (OSError, ValueError, sr.RegistryError) as e:
        _die(f"{src}: {e}")
    os.makedirs(sr.CONFIG_DIR, exist_ok=True)
    if not args.from_file:                      # the example's base configs, as templates to edit
        for root, _dirs, files in os.walk(sr.EXAMPLE_CONFIG_DIR):
            for n in files:
                s_ = os.path.join(root, n)
                d = os.path.join(sr.CONFIG_DIR, os.path.relpath(s_, sr.EXAMPLE_CONFIG_DIR))
                if os.path.exists(d) and not args.force_configs:
                    print(f"  kept    {d}")
                    continue
                os.makedirs(os.path.dirname(d), exist_ok=True)
                shutil.copy2(s_, d)
                print(f"  copied  {d} (template: edit its paths)")
    sr.save_registry(reg)
    print(f"  wrote   {sr.REGISTRY_FILE} (from {src})")
    groups = sr.load_groups()
    if not groups["slots"]:
        groups["slots"]["1"] = {"name": "every model, unloaded", "saved": int(time.time()),
                                "members": [{"model": k, "profile": m["default_profile"]}
                                            for k, m in reg["models"].items()]}
        groups["boot"] = 1
        sr.save_groups(groups)
        print(f"  wrote   {sr.GROUPS_FILE} (slot 1 = every model, started at boot)")
    for d in (sr.RUN_DIR, sr.BENCH_DIR, sr.LOG_DIR):
        os.makedirs(d, exist_ok=True)
    if sr.router_settings(reg)["require_api_key"]:
        new = not os.path.exists(sr.API_KEYS_FILE)
        sr.ensure_api_keys()
        print(f"  {'wrote ' if new else 'kept  '}  {sr.API_KEYS_FILE} (the clients' API keys: `strata_manager.py apikey`)")
    _chown_run_user(sr.MGR_DIR)
    _chown_run_user(sr.LOG_DIR)
    _seed_api_tester(reg, force=True)
    missing = sorted({sr.resolve(p["config"]) for m in reg["models"].values() for p in m["profiles"].values()
                      if p.get("config") and not os.path.exists(sr.resolve(p["config"]))})
    for m in missing:
        print(f"  todo    write the base run config {m}")
    print(f"\n  Next: edit {sr.REGISTRY_FILE} for your engines and models, `strata_manager.py doctor`,\n"
          "        then `strata_manager.py router install` (writes and starts the systemd unit).")


# The settings the installed router needs: it does not read local.env, so the unit carries them.
UNIT_ENV = ("STRATA_MGR_ROOT", "STRATA_MGR_DIR", "STRATA_MGR_LOG_DIR", "STRATA_MGR_RUN_HOME", "STRATA_MGR_USER",
            "STRATA_MGR_ALLOWED_HOSTS")


def _unit_env() -> str:
    vals = {"STRATA_MGR_ROOT": sr.STRATA_ROOT, "STRATA_MGR_DIR": sr.MGR_DIR, "STRATA_MGR_LOG_DIR": sr.LOG_DIR,
            "STRATA_MGR_RUN_HOME": sr.RUN_HOME, "STRATA_MGR_USER": sr.RUN_USER,
            "STRATA_MGR_ALLOWED_HOSTS": os.environ.get("STRATA_MGR_ALLOWED_HOSTS", "")}
    out = []
    for k in UNIT_ENV:
        v = vals[k]
        if not v:
            continue
        if any(c in v for c in '"\\\n%$'):
            _die(f"{k}={v!r}: quotes, backslashes, %, $ or newlines can't go into the systemd unit")
        out.append(f'Environment="{k}={v}"')
    return "\n".join(out)


def _unit_text() -> str:
    return f"""# Written by {os.path.join(HERE, 'strata_manager.py')} (router install), version {sr.VERSION}.
# Edit there (or local.env), not here: the next `router install` rewrites this file.
[Unit]
Description=Strata router: one GPU owner for the Strata / Maya model servers
Documentation=file://{os.path.join(HERE, 'README.md')}
Wants=network-online.target
After=network-online.target nvidia-persistenced.service
RequiresMountsFor={sr.STRATA_ROOT}

[Service]
Type=simple
User={sr.RUN_USER}
Group={sr.RUN_USER}
WorkingDirectory={sr.RUN_HOME}
Environment=HOME={sr.RUN_HOME} PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
{_unit_env()}
ExecStart=/usr/bin/python3 {INSTALL_DIR}/strata_router.py --boot
Restart=on-failure
RestartSec=10
# The frontends and engines run in this unit's cgroup. Only the router gets SIGTERM: it stops each
# frontend in order (which stops its engine); whatever is left at TimeoutStopSec gets SIGKILL.
# control-group would SIGTERM every process at once: frontends see a second stop signal
# (KeyboardInterrupt tracebacks) and engines die mid-request before their frontend stops them.
KillMode=mixed
TimeoutStopSec=120
LimitMEMLOCK=infinity
LimitNOFILE=1048576
# Hardening that leaves the GPUs alone. Not here on purpose: NoNewPrivileges / ProtectKernelModules (CUDA may
# run the setuid nvidia-modprobe to load nvidia-uvm), DevicePolicy / ProtectClock (they close /dev/nvidia*),
# PrivateTmp (engines and tools outside the unit may share /tmp).
ProtectSystem=full
ProtectKernelTunables=yes
ProtectControlGroups=yes
RestrictRealtime=yes
RestrictSUIDSGID=yes
LockPersonality=yes

[Install]
WantedBy=multi-user.target
"""


def _unsafe_source() -> list[str]:
    """Why the code in HERE must not be installed: the router runs whatever is copied, so the checkout must be
    root's and nobody else may write it (or the folder above it)."""
    bad = []
    for p in [os.path.dirname(HERE), HERE] + [os.path.join(HERE, f) for f in INSTALL_FILES]:
        try:
            st = os.stat(p)
        except OSError as e:
            bad.append(f"{p}: {e.strerror}")
            continue
        if st.st_uid != 0:
            bad.append(f"{p} is owned by uid {st.st_uid}, not root")
        if st.st_mode & 0o022:
            bad.append(f"{p} is group/world-writable ({oct(st.st_mode & 0o777)})")
    return bad


def _git(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", HERE, *a], capture_output=True, text=True)


def _code_version() -> str:
    """VERSION plus the checkout's commit, e.g. 1.1.0 (a1b2c3d), with -dirty for local edits."""
    ver = sr.VERSION
    try:                                  # the file on disk: after `update` moved the checkout, not what this
        with open(os.path.join(HERE, "strata_registry.py")) as f:     # process imported before it
            m = re.search(r'^VERSION = "([^"]+)"', f.read(), re.M)
        ver = m.group(1) if m else ver
    except OSError:
        pass
    r = _git("describe", "--always", "--dirty", "--exclude", "*")
    return f"{ver} ({r.stdout.strip()})" if r.returncode == 0 and r.stdout.strip() else ver


def _installed_version() -> str:
    try:
        with open(os.path.join(INSTALL_DIR, "VERSION")) as f:
            return f.read().strip()
    except OSError:
        return "unknown"


def _install_files() -> None:
    bad = _unsafe_source()
    if bad:
        _die("not installing from a checkout others can write:\n    " + "\n    ".join(bad)
             + f"\n  fix: chown -R root:root {HERE} && chmod -R go-w {HERE}")
    os.makedirs(INSTALL_DIR, mode=0o755, exist_ok=True)
    os.chown(INSTALL_DIR, 0, 0)
    os.chmod(INSTALL_DIR, 0o755)
    for f in INSTALL_FILES:
        with open(os.path.join(HERE, f)) as fh:
            sr._atomic_write(os.path.join(INSTALL_DIR, f), fh.read(), 0o644)
    sr._atomic_write(os.path.join(INSTALL_DIR, "VERSION"), _code_version() + "\n", 0o644)
    print(f"  copied {', '.join(INSTALL_FILES)} -> {INSTALL_DIR} ({_code_version()})")


def _file_hash(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return ""


def _install_stale() -> list[str]:
    return [f for f in INSTALL_FILES
            if _file_hash(os.path.join(HERE, f)) != _file_hash(os.path.join(INSTALL_DIR, f))]


def _systemctl(*a, check=False) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", *a], capture_output=True, text=True, check=check)


def _unit_state() -> tuple[str, str]:
    act = _systemctl("is-active", UNIT_NAME).stdout.strip() or "unknown"
    en = _systemctl("is-enabled", UNIT_NAME).stdout.strip() or "not installed"
    return act, en


def cmd_router(args):
    act = args.action
    if act == "install":
        if not os.path.exists(sr.REGISTRY_FILE):
            _die("no registry yet: run `strata_manager.py init` first")
        _reg()
        unit = _unit_text()
        _install_files()
        sr._atomic_write(UNIT_FILE, unit, 0o644)
        print(f"  wrote  {UNIT_FILE}")
        _systemctl("daemon-reload")
        _systemctl("enable", UNIT_NAME)
        r = _systemctl("restart", UNIT_NAME)
        print(f"  enabled and (re)started {UNIT_NAME}" + (f": {r.stderr.strip()}" if r.returncode else ""))
        _wait_router_up()
        return
    if act == "uninstall":
        _systemctl("disable", "--now", UNIT_NAME)
        for p in [UNIT_FILE] + [os.path.join(INSTALL_DIR, f) for f in (*INSTALL_FILES, "VERSION")]:
            try:
                os.remove(p)
                print(f"  removed {p}")
            except FileNotFoundError:
                pass
        _systemctl("daemon-reload")
        return
    if act in ("start", "stop", "restart"):
        if act != "stop" and _install_stale():
            print(f"  note: {', '.join(_install_stale())} changed since the install; `router install` updates it")
        r = _systemctl(act, UNIT_NAME)
        print(f"  systemctl {act} {UNIT_NAME}: {'ok' if r.returncode == 0 else r.stderr.strip()}")
        if act != "stop":
            _wait_router_up()
        return
    if act == "logs":
        os.execvp("journalctl", ["journalctl", "-u", UNIT_NAME, "-n", str(args.lines)] + (["-f"] if args.follow else []))
    a, e = _unit_state()
    print(f"  {UNIT_NAME}: {a}, {e}; main pid {_router_pid() or '-'}")
    stale = _install_stale()
    print(f"  installed copy in {INSTALL_DIR}: {_installed_version()}, "
          + ("up to date" if not stale else f"STALE ({', '.join(stale)}): `router install` updates it"))
    print(f"  this checkout: {_code_version()}")
    st = _status()
    if st:
        r = st["router"]
        print(f"  router {r['version']} pid {r['pid']}, up {_fmt_secs(time.time() - r['started'])}, "
              f"port {r['host']}:{r['port']}, owner {r['owner'] or 'none'}")


def _wait_router_up(timeout: float = 30) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if _status(timeout=2):
            print(f"  router answering on :{_router_port()}")
            return
        time.sleep(1)
    print(f"  the router did not answer within {timeout:.0f}s -- `journalctl -u {UNIT_NAME}`")


# =============================================================================
# STATUS / LIST
# =============================================================================
STATE_COLORS = {"loaded": _C_GREEN, "loading": _C_CYAN, "starting": _C_CYAN, "waiting-gpu": _C_YELLOW,
                "unloading": _C_YELLOW, "idle": 0, "down": _C_DIM, "off": _C_DIM, "error": _C_RED}


def _at_once(m: dict) -> str:
    """'2 at once', with a pending restart or a Strata engine that took fewer slots than asked."""
    n = m.get("parallel") or 1
    out = f"{n} at once"
    run = m.get("parallel_running")
    if run is not None and run != n:
        out += f" (running {run} until a restart)"
    took = (m.get("live") or {}).get("parallel")
    if m.get("state") == "loaded" and isinstance(took, int) and took and took != (run or n):
        out += f" (engine took {took})"
    return out


def _model_line(k: str, m: dict) -> str:
    bits = [f"{m['state']:<11}", _at_once(m)]
    if m["pinned"]:
        bits.append("pinned")
    if m["inflight"] or m["waiting"]:
        bits.append(f"{m['inflight']} running / {m['waiting']} waiting")
    live = m.get("live") or {}
    if m["state"] == "loaded" and live.get("tok_s"):
        bits.append(f"{live['tok_s']:.0f} tok/s")
    if m.get("idle_left_s") is not None:
        bits.append(f"unloads in {_fmt_secs(m['idle_left_s'])}")
    if m["state"] == "waiting-gpu" and m.get("note"):
        bits.append(m["note"][:90])
    if m.get("listen_error"):
        bits.append(f"PORT: {m['listen_error'][:60]}")
    if m.get("error"):
        bits.append(f"ERROR: {m['error'][:160]}")
    return "  ".join(bits)


def _engine_update_line() -> str:
    try:
        reg = sr.load_registry()
        se.check(reg)                      # GitHub at most every 6 h
        ups = se.pending(reg)
    except (sr.RegistryError, se.EngineError, OSError):
        return ""
    return ("Engine updates: " + "; ".join(f"{u['engine']} {u['running']} -> {u['latest']}" for u in ups)
            + "  (`engines`)") if ups else ""


def cmd_status(args):
    st = _status()
    reg = _reg()
    a, e = _unit_state()
    if st is None:
        print(f"  Router: NOT RUNNING ({UNIT_NAME}: {a}, {e})")
        return
    r = st["router"]
    print(f"  Router :{r['port']} up {_fmt_secs(time.time() - r['started'])} ({a}, {e})   "
          f"GPU owner: {r['owner'] or 'none'}" + (f" for {_fmt_secs(r['owner_since_s'])}" if r["owner"] else "")
          + (f"   swapping -> {r['swapping']}" if r["swapping"] else ""))
    if r["hold"]:
        print(f"  HOLD: {r['hold']['reason']} until {time.strftime('%H:%M', time.localtime(r['hold']['until']))}")
    names = [k["name"] for k in st.get("api_keys") or []]
    print("  API keys: " + (f"required; {len(names)} ({', '.join(names)}): `strata_manager.py apikey`" if r.get("api_key")
                            else "none: anyone who reaches the ports can use them"))
    print()
    for k, m in st["models"].items():
        print(f"  {'●' if m['state'] == 'loaded' else '○'} {m['name']:<25} :{m['port']:<6} "
              f"{m['profile']:<12} {_model_line(k, m)}")
        if args.verbose:
            print(f"      names: {', '.join(m['names'])}   backend :{m['backend_port']}  pid {m['pid'] or '-'}  "
                  f"requests {m['requests']}")
            print(f"      {m['profile_desc']}")
    print()
    tk = st["tokens"]
    w = tk["windows"]
    print("  Tokens in/out: " + "   ".join(f"{lbl} {_fmt_tokens(v[0])}/{_fmt_tokens(v[1])}"
                                          for lbl, v in w.items()) +
          f"   all {_fmt_tokens(tk['all'][0])}/{_fmt_tokens(tk['all'][1])}")
    gs = _query_gpus()
    if gs:
        print("  GPUs: " + "   ".join(f"GPU{g['index']} {g['used_mb'] // 1024}/{g['total_mb'] // 1024}G "
                                      f"{g['util_pct'] or 0:.0f}%" for g in gs))
    stale = _install_stale()
    if stale:
        print(f"\n  note: the installed router is older than this checkout ({', '.join(stale)}): "
              "`strata_manager.py router install`")
    ups = _engine_update_line()
    if ups:
        print(f"\n  {_c(ups, _C_YELLOW)}")


def cmd_list(args):
    reg = _reg()
    st = _status() or {"models": {}}
    rs = sr.router_settings(reg)
    print(f"  Router port :{rs['port']} (model by name; default {rs.get('default_model') or 'the loaded one'})\n")
    for k, m in reg["models"].items():
        live = st["models"].get(k) or {}
        e = reg["engines"][m["engine"]]
        print(f"  {k:<10} {m.get('name', k):<25} :{m['port']}  engine {m['engine']} ({e.get('api', 'strata')})  "
              f"{live.get('state', '?')}")
        print(f"             names: {', '.join(sr.model_names(k, m))}")
        for pn in m["profiles"]:
            eff = sr.effective_profile(m, pn)
            mark = "*" if pn == live.get("profile", m["default_profile"]) else " "
            dflt = " (default)" if pn == m["default_profile"] else ""
            print(f"           {mark} {pn:<12}{dflt:<10} {eff['desc'][:110]}")
        print()


def cmd_tokens(args):
    st = _status()
    if st is None:
        doc = sr.read_json(sr.TOKENS_FILE, {}) or {}
        models = doc.get("models") or {}
        print("  (router not running: the saved all-time counts)")
        for k, v in models.items():
            print(f"  {k:<12} in {_fmt_tokens(v.get('in', 0)):>8}   out {_fmt_tokens(v.get('out', 0)):>8}")
        return
    if args.poll:
        _ctl("poll", timeout=60)
        st = _status()
    tk = st["tokens"]
    print(f"  {'model':<12} {'in':>9} {'out':>9}   last")
    for k, v in tk["models"].items():
        last = time.strftime("%Y-%m-%d %H:%M", time.localtime(v["last"])) if v.get("last") else "-"
        print(f"  {k:<12} {_fmt_tokens(v['in']):>9} {_fmt_tokens(v['out']):>9}   {last}")
    print(f"  {'all':<12} {_fmt_tokens(tk['all'][0]):>9} {_fmt_tokens(tk['all'][1]):>9}\n")
    for lbl, v in tk["windows"].items():
        print(f"  last {lbl:<5} in {_fmt_tokens(v[0]):>8}   out {_fmt_tokens(v[1]):>8}")


# =============================================================================
# START / STOP / LOAD / PROFILES
# =============================================================================
def cmd_start(args):
    reg = _reg()
    key = _model_key(reg, args.model)
    if args.profile and args.profile not in reg["models"][key]["profiles"]:
        _die(f"{key} has no profile {args.profile!r} ({', '.join(reg['models'][key]['profiles'])})")
    _need_router()
    print(f"  starting {key}" + (f" ({args.profile})" if args.profile else "") +
          (" and loading it (waits for the GPUs)..." if args.load else ""))
    r = _ctl("enable", model=key, profile=args.profile, load=bool(args.load))
    print(f"  {key}: serving on :{reg['models'][key]['port']} with profile {r.get('profile')}"
          + ("" if args.load else " (loads on the first request)"))


def cmd_stop(args):
    reg = _reg()
    key = _model_key(reg, args.model)
    _need_router()
    _ctl("disable", model=key)
    print(f"  {key}: stopped (port {reg['models'][key]['port']} closed)")


def cmd_stop_all(args):
    st = _need_router()
    for k, m in st["models"].items():
        if m["enabled"]:
            _ctl("disable", model=k)
            print(f"  {k}: stopped")


def cmd_restart(args):
    reg = _reg()
    key = _model_key(reg, args.model)
    if args.profile and args.profile not in reg["models"][key]["profiles"]:
        _die(f"{key} has no profile {args.profile!r} ({', '.join(reg['models'][key]['profiles'])})")
    _need_router()
    r = _ctl("restart", model=key, profile=args.profile)
    print(f"  {key}: restarted with profile {r.get('profile')}")


def cmd_load(args):
    reg = _reg()
    key = _model_key(reg, args.model)
    _need_router()
    if args.profile:
        cur = (_status() or {}).get("models", {}).get(key, {}).get("profile")
        if cur != args.profile:
            _ctl("restart", model=key, profile=args.profile)
    t0 = time.time()
    print(f"  loading {key} (unloads the current owner after its running turn; waits for free GPUs)...")
    _ctl("load", model=key, wait=not args.no_wait)
    print(f"  {key}: " + ("loading in the background" if args.no_wait else f"loaded in {time.time() - t0:.0f}s"))


def cmd_unload(args):
    reg = _reg()
    key = _model_key(reg, args.model) if args.model else None
    _need_router()
    r = _ctl("unload", model=key, force=args.force)
    print(f"  {key or 'GPU owner'}: {r.get('result')}")


def cmd_keepalive(args):
    reg = _reg()
    key = _model_key(reg, args.model)
    _need_router()
    on = not args.off
    _ctl("pin", model=key, on=on, load=on and not args.no_load)
    print(f"  {key}: " + ("pinned -- never idle-unloaded or swapped out; requests for other models get 503 "
                          "until `keepalive --off`" if on else "unpinned"))


def cmd_hold(args):
    _need_router()
    if args.off:
        _ctl("hold", on=False)
        print("  hold released")
        return
    secs = _parse_duration(args.duration)
    r = _ctl("hold", on=True, seconds=secs, reason=args.reason or "strata_manager.py hold",
             unload=not args.keep_loaded)
    print(f"  GPUs on hold until {time.strftime('%H:%M', time.localtime(r['until']))}: the loaded model is "
          "unloaded and every load is refused (503) until then or `hold --off`")


def _parse_kv(items, what) -> dict:
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep:
            _die(f"{what} {it!r}: use NAME=VALUE")
        out[k.strip()] = None if v.strip().lower() in ("none", "null", "-") else v.strip()
    return out


def cmd_profiles(args):
    reg = _reg()
    key = _model_key(reg, args.model)
    m = reg["models"][key]
    if args.edit:
        editor = os.environ.get("EDITOR") or shutil.which("nano") or "vi"
        before = json.dumps(reg, sort_keys=True)
        subprocess.call([editor, sr.REGISTRY_FILE])
        try:
            sr.load_registry()
        except sr.RegistryError as e:
            print(f"  the registry no longer validates: {e}\n  (fix it and run `strata_manager.py reload`)")
            return
        if json.dumps(sr.load_registry(), sort_keys=True) != before and _status():
            print("  " + "; ".join(_ctl("reload").get("notes") or ["registry reloaded"]))
        return
    if args.add:
        if args.add in m["profiles"] and not args.force:
            _die(f"{key} already has a profile {args.add!r} (--force replaces it)")
        prof: dict = {"desc": args.desc or ""}
        if args.config:
            prof["config"] = os.path.abspath(args.config)
        else:
            prof["extends"] = args.extends or m["default_profile"]
        sa = _parse_kv(args.arg, "--arg")
        sa = {k: (True if v == "" else v) for k, v in sa.items()}
        if sa:
            prof["set_args"] = sa
        env = _parse_kv(args.env, "--env")
        if env:
            prof["env"] = env
        m["profiles"][args.add] = prof
        _save_registry(reg)
        print(f"  {key}: profile {args.add} saved")
        if _status():
            _ctl("reload")
        return
    if args.remove:
        if args.remove not in m["profiles"]:
            _die(f"{key} has no profile {args.remove!r}")
        if args.remove == m["default_profile"]:
            _die("that is the default profile; set another default first")
        users = [p for p, v in m["profiles"].items() if v.get("extends") == args.remove]
        if users:
            _die(f"{', '.join(users)} extend(s) it")
        del m["profiles"][args.remove]
        _save_registry(reg)
        print(f"  {key}: profile {args.remove} removed")
        if _status():
            _ctl("reload")
        return
    if args.default:
        if args.default not in m["profiles"]:
            _die(f"{key} has no profile {args.default!r}")
        m["default_profile"] = args.default
        _save_registry(reg)
        print(f"  {key}: default profile is now {args.default} (a running server keeps its profile until "
              f"`restart {key} --profile {args.default}`)")
        if _status():
            _ctl("reload")
        return
    st = (_status() or {}).get("models", {}).get(key, {})
    print(f"  {m.get('name', key)} -- profiles (* running, default {m['default_profile']})\n")
    for pn, p in m["profiles"].items():
        eff = sr.effective_profile(m, pn)
        mark = "*" if pn == st.get("profile") else " "
        print(f"  {mark} {pn}")
        print(f"      {eff['desc']}")
        base = f"extends {p['extends']}" if p.get("extends") else f"config {p.get('config')}"
        extra = []
        if p.get("set_args"):
            extra.append("args " + " ".join(f"{k} {v}" for k, v in p["set_args"].items()))
        if p.get("env"):
            extra.append("env " + " ".join(f"{k}={v}" for k, v in p["env"].items()))
        print(f"      {base}" + ("; " + "; ".join(extra) if extra else ""))
    print(f"\n  `settings {key} --profile NAME` shows the full command and run config.")


def cmd_settings(args):
    reg = _reg()
    key = _model_key(reg, args.model)
    m = reg["models"][key]
    st = (_status() or {}).get("models", {}).get(key, {})
    prof = args.profile or st.get("profile") or m["default_profile"]
    if prof not in m["profiles"]:
        _die(f"{key} has no profile {prof!r}")
    e = reg["engines"][m["engine"]]
    try:
        cfg = sr.build_run_config(key, m, prof, sr.router_settings(reg)["allowed_hosts"],
                                  "<backend.key>" if _key_required(reg) else "", reg=reg)
    except sr.RegistryError as ex:
        _die(str(ex))
    argv = sr.frontend_argv(reg, key, prof, sr.run_config_path(key))
    if args.json:
        print(json.dumps(cfg, indent=1))
        return
    eff = sr.effective_profile(m, prof)
    print(f"  {m.get('name', key)}  [{prof}]  {eff['desc']}\n")
    print(f"  public      :{m['port']} (and :{_router_port(reg)} as {', '.join(sr.model_names(key, m)[:3])})")
    print(f"  frontend    127.0.0.1:{m['backend_port']}  engine {m['engine']} ({e.get('api')})  cwd {e.get('cwd')}")
    print(f"  idle unload {sr.idle_unload_for(reg, key, prof):.0f}s   GPUs {m.get('gpus')}")
    print(f"  base config {sr.resolve(eff['config'])}")
    print(f"\n  frontend command:\n    {shlex.join(argv)}")
    print(f"\n  engine: {cfg.get('exe')}")
    args_l = cfg.get("args") or []
    i = 0
    print("  engine args:")
    while i < len(args_l):
        if i + 1 < len(args_l) and not args_l[i + 1].startswith("--"):
            print(f"    {args_l[i]} {args_l[i + 1]}")
            i += 2
        else:
            print(f"    {args_l[i]}")
            i += 1
    if cfg.get("env"):
        print("  engine env:")
        for k2, v in cfg["env"].items():
            print(f"    {k2}={v}")
    for k2 in ("model_name", "tokenizer", "sampling", "user_args", "drafting", "max_context"):
        if k2 in cfg:
            print(f"  {k2}: {cfg[k2]}")
    print(f"  engine log: {cfg['log']}")


def cmd_reload(args):
    _reg()
    _need_router()
    notes = _ctl("reload").get("notes") or []
    print("  registry reloaded" + ("".join(f"\n  - {n}" for n in notes)))


def _parallel_cell(reg: dict, k: str, sm: dict) -> str:
    """'2 at once', '2 at once (running 1 until a restart)' or '2 at once, engine took 1': asked, what the
    frontend started with, and what a Strata engine reports it took (fewer when the slots do not fit in VRAM)."""
    try:
        n = sr.parallel_for(reg, k, sm.get("profile") or reg["models"][k]["default_profile"])
    except (sr.RegistryError, KeyError):
        return "?"
    out = f"{n} at once"
    run = sm.get("parallel_running")
    if run is not None and run != n:
        out += f" (running {run} until a restart)"
    took = (sm.get("live") or {}).get("parallel")
    if sm.get("state") == "loaded" and isinstance(took, int) and took and took != (run or n):
        out += f", engine took {took}"
    return out


def _apply_parallel(reg: dict, keys: list[str], now: bool) -> None:
    """After a parallel change: re-read the registry, restart the idle frontends so their next load runs it;
    a loaded model restarts only with now (it reloads at once, ~30-50 s)."""
    st = _status()
    if not st:
        print("  the router is not running: the setting applies when it starts")
        return
    _ctl("reload")
    for k in keys:
        sm = st["models"].get(k) or {}
        want = sr.parallel_for(reg, k, sm.get("profile") or reg["models"][k]["default_profile"])
        if sm.get("parallel_running") in (None, want):
            continue                                   # no frontend running, or already that
        if st["router"]["owner"] == k or sm.get("state") in ("loading", "starting"):
            if now:
                print(f"  {k}: restarting (it reloads with {want} at once)")
                _ctl("restart", model=k)
            else:
                print(f"  {k} is loaded: the change applies at its next start (`restart {k}`, or --now)")
        else:
            _ctl("restart", model=k)
            print(f"  {k}: frontend restarted (not loaded; its next load runs {want} at once)")


def cmd_parallel(args):
    reg = _reg()
    rs = sr.router_settings(reg)
    if args.default is not None:
        reg.setdefault("router", {})["parallel"] = args.default
        sr.validate(reg)
        _save_registry(reg)
        print(f"  default: {args.default} request(s) at once for every model without its own setting")
        _apply_parallel(reg, list(reg["models"]), args.now)
        return
    if args.model:
        key = _model_key(reg, args.model)
        m = reg["models"][key]
        if args.n is None:
            _die("give a number 1..8, or `default` to follow router.parallel")
        target = m
        if args.profile:
            if args.profile not in m["profiles"]:
                _die(f"{key} has no profile {args.profile!r}")
            target = m["profiles"][args.profile]
        if args.n == "default":
            target.pop("parallel", None)
        else:
            try:
                target["parallel"] = int(args.n)
            except ValueError:
                _die("give a number 1..8, or `default`")
        try:
            sr.validate(reg)
        except sr.RegistryError as e:
            _die(str(e))
        _save_registry(reg)
        where = f"{key}/{args.profile}" if args.profile else key
        print(f"  {where}: " + ("follows the default" if args.n == "default" else f"{args.n} request(s) at once"))
        _apply_parallel(reg, [key], args.now)
        return
    st = (_status() or {}).get("models", {})
    print(f"  Requests each engine runs at once (default {rs['parallel']}; 1 = one at a time, the rest queue)\n")
    for k, m in reg["models"].items():
        sm = st.get(k) or {}
        prof = sm.get("profile") or m["default_profile"]
        src = sr.parallel_source(reg, k, prof)
        how = reg["engines"][m["engine"]].get("parallel_arg") or '"parallel" (run config)'
        print(f"  {m.get('name', k)[:25]:<25} {prof:<12} {_parallel_cell(reg, k, sm):<28} "
              f"from {src:<8} engine: {how}")
    print("\n  `parallel MODEL N [--profile P] [--now]`, `parallel MODEL default`, `parallel --default N`")


# =============================================================================
# GROUPS / AUTOSTART
# =============================================================================
def cmd_groups(args):
    doc = sr.load_groups()
    slots = doc["slots"]
    act, slot = args.action, args.slot
    if act == "list":
        if not slots:
            print("  no saved groups (`groups save N` saves what is running now)")
        for n in sorted(slots, key=int):
            g = slots[n]
            boot = "  [boot]" if doc["boot"] == int(n) else ""
            mem = ", ".join(f"{x['model']}:{x.get('profile') or 'default'}"
                            + (" pinned" if x.get("pinned") else "") + (" preload" if x.get("preload") else "")
                            for x in g.get("members", []))
            print(f"  {n}. {g.get('name') or '(unnamed)'}{boot}\n     {mem}")
        return
    if not 1 <= slot <= sr.GROUP_SLOTS:
        _die(f"give a slot number 1-{sr.GROUP_SLOTS}")
    if act == "save":
        st = _need_router()
        members = [{"model": k, "profile": m["profile"], **({"pinned": True} if m["pinned"] else {}),
                    **({"preload": True} if args.preload and m["state"] == "loaded" else {})}
                   for k, m in st["models"].items() if m["enabled"]]
        slots[str(slot)] = {"name": args.name or slots.get(str(slot), {}).get("name", ""),
                            "saved": int(time.time()), "members": members}
        sr.save_groups(doc)
        _chown_run_user(sr.GROUPS_FILE)
        print(f"  slot {slot} saved: {', '.join(x['model'] + ':' + x['profile'] for x in members)}")
        return
    g = slots.get(str(slot))
    if g is None:
        _die(f"slot {slot} is empty")
    if act == "show":
        print(json.dumps(g, indent=1))
        return
    if act == "clear":
        del slots[str(slot)]
        sr.save_groups(doc)
        print(f"  slot {slot} cleared")
        return
    if act == "restore":
        st = _need_router()
        want = {x["model"]: x for x in g.get("members", [])}
        for k, m in st["models"].items():
            if k not in want and m["enabled"]:
                _ctl("disable", model=k)
                print(f"  {k}: stopped")
        for k, x in want.items():
            if k not in st["models"]:
                print(f"  {k}: not in the registry; skipped")
                continue
            _ctl("enable", model=k, profile=x.get("profile"))
            _ctl("pin", model=k, on=bool(x.get("pinned")), load=False)
            print(f"  {k}: serving ({x.get('profile') or 'default'}{', pinned' if x.get('pinned') else ''})")
        for k, x in want.items():
            if x.get("preload") or x.get("pinned"):
                print(f"  {k}: loading...")
                _ctl("load", model=k, wait=bool(args.wait))


def cmd_autostart(args):
    doc = sr.load_groups()
    a, e = _unit_state()
    if args.action == "set":
        if str(args.slot) not in doc["slots"]:
            _die(f"slot {args.slot} is empty (`groups save {args.slot}` first)")
        doc["boot"] = args.slot
        sr.save_groups(doc)
        _chown_run_user(sr.GROUPS_FILE)
        if e != "enabled":
            _systemctl("enable", UNIT_NAME)
        print(f"  at boot the router starts group slot {args.slot}; {UNIT_NAME} enabled")
        return
    if args.action == "off":
        doc["boot"] = 0
        sr.save_groups(doc)
        print("  no boot group: after a reboot the router restores what was serving before it")
        return
    b = doc["boot"]
    print(f"  {UNIT_NAME}: {e} ({a})")
    if b and str(b) in doc["slots"]:
        g = doc["slots"][str(b)]
        print(f"  boot group: slot {b} ({g.get('name') or 'unnamed'}): "
              + ", ".join(x["model"] + ":" + (x.get("profile") or "default") for x in g.get("members", [])))
    else:
        print("  boot group: none (the router restores the last state after a reboot)")


# =============================================================================
# TEST / BENCHMARK
# =============================================================================
def _stream_chat(port: int, model: str, prompt: str, max_tokens: int, timeout: float = 3600,
                 extra: dict | None = None) -> dict:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "stream": True,
                       "stream_options": {"include_usage": True}, **(extra or {})}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", **_api_headers()})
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


def _steady_tps(t: list[float], window: float = BENCH_WINDOW) -> float:
    n = len(t)
    span_all = t[-1] - t[0] if n >= 2 else 0.0
    if n < STEADY_MIN_TOKENS or span_all < STEADY_MIN_SPAN:
        return 0.0
    if span_all < window:
        return (n - 1) / span_all
    best, left = 0.0, 0
    for right in range(1, n):
        while t[right] - t[left] > window:
            left += 1
        span = t[right] - t[left]
        if span >= window * 0.8:
            best = max(best, (right - left) / span)
    return best or (n - 1) / span_all


def _decode_tps(res: dict) -> float:
    """Generated tokens per second after the first token: the usage count when the server reports one
    (a chunk can carry several tokens with speculative decoding), else the streamed chunks."""
    t = res["times"]
    if len(t) < 2:
        return 0.0
    n = int((res.get("usage") or {}).get("completion_tokens") or 0) or len(t)
    return (n - 1) / max(1e-6, t[-1] - t[0])


def cmd_test(args):
    reg = _reg()
    key = _model_key(reg, args.model)
    m = reg["models"][key]
    st = _need_router()
    if st["router"]["owner"] != key:
        print(f"  {key} is not loaded: this request loads it first (owner now: {st['router']['owner'] or 'none'})")
    print(f"  POST :{m['port']}/v1/chat/completions  max_tokens {args.max_tokens}\n")
    try:
        res = _stream_chat(m["port"], sr.model_names(key, m)[0], args.prompt or TEST_PROMPT, args.max_tokens)
    except (RuntimeError, OSError) as e:
        _die(str(e))
    if res["reasoning"]:
        print("  [thinking] " + res["reasoning"][:400].replace("\n", " ") + ("..." if len(res["reasoning"]) > 400 else ""))
    print("  " + (res["text"][:1500] or "(no content)").replace("\n", "\n  "))
    u = res["usage"]
    print(f"\n  first token {res['ttft']:.2f}s   decode {_decode_tps(res):.1f} tok/s"
          + (f"   tokens: prompt {u.get('prompt_tokens')} / completion {u.get('completion_tokens')}" if u else ""))


_LOG_WORDS = {
    "unit": ["pump", "valve", "boiler", "chiller", "compressor", "fan", "heater", "sensor", "relay", "inverter",
             "turbine", "gearbox", "conveyor", "press", "mixer", "filter"],
    "site": ["north yard", "east wing", "dock 4", "line 7", "the roof", "basement B", "hall 2", "the annex"],
    "who": ["Adaeze", "Bjorn", "Chen", "Dalia", "Emeka", "Farah", "Goran", "Hana", "Ivo", "Jun", "Kalani", "Lior"],
    "what": ["reported a pressure drop", "tripped its breaker", "ran hot", "logged a vibration spike",
             "was serviced", "failed a self-test", "came back online", "drew excess current",
             "missed a heartbeat", "was recalibrated", "leaked coolant", "passed inspection"],
}


def _bench_prompt(tokens: int, seed: int | None = None) -> str:
    """About `tokens` tokens of varied maintenance-log text, then a question about it.

    Varied on purpose: repeated filler lets lookup/speculative decoding copy from the prompt and inflates
    decode speed. A random first line makes every prompt new, so no prefix cache can answer it."""
    import random
    rng = random.Random(seed if seed is not None else time.time_ns())
    w = _LOG_WORDS
    lines = [f"Log export {rng.getrandbits(64):016x}. Each line is one maintenance record."]
    n = 0
    while n * 41 < tokens:                                       # a record is ~41 tokens (Qwen3.8)
        n += 1
        lines.append(f"Record {n}: at {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d} the {rng.choice(w['unit'])} "
                     f"in {rng.choice(w['site'])} {rng.choice(w['what'])} ({rng.uniform(1, 999):.1f} units); "
                     f"{rng.choice(w['who'])} filed ticket {rng.randint(10000, 99999)}.")
    who = rng.choice(w["who"])
    return ("\n".join(lines) + f"\n\nWhich three of these records about {who} look most serious, and why? "
            "Answer in one short paragraph.")


def _bench_one(port: int, model: str, runs: int, warmup: int, max_tokens: int, prompt_tokens: list[int],
               thinking: bool = False, context: int | None = None, long_max_tokens: int = 128) -> dict:
    extra = {} if thinking else NO_THINK
    out = {"classes": {}, "long": []}
    for i in range(warmup):
        print(f"    warmup {i + 1}/{warmup}...", flush=True)
        _stream_chat(port, model, BENCH_PROMPTS["chat"], 64, extra=extra)
    for cls, prompt in BENCH_PROMPTS.items():
        rates = []
        for i in range(runs):
            res = _stream_chat(port, model, prompt, max_tokens, extra=extra)
            n = (res["usage"] or {}).get("completion_tokens") or len(res["times"])
            rates.append(round(_decode_tps(res), 2))
            print(f"    {cls:<6} run {i + 1}/{runs}: {rates[-1]:6.1f} tok/s  ({n} tok, ttft {res['ttft']:.2f}s)",
                  flush=True)
        out["classes"][cls] = round(statistics.median(rates), 2)   # of 2 runs: their mean, not the faster
        out.setdefault("runs", {})[cls] = rates
    for want in prompt_tokens or []:
        # ~10% headroom: the filler's token estimate is rough, and the answer needs room too.
        if context and want * 1.1 + long_max_tokens > context:
            print(f"    long {want:>7}: skipped (context {context})")
            out["long"].append({"want": want, "skipped": f"context {context}"})
            continue
        t0 = time.monotonic()
        res = _stream_chat(port, model, _bench_prompt(want), long_max_tokens, extra=extra)
        n = int((res["usage"] or {}).get("prompt_tokens") or want)
        r = {"want": want, "prompt_tokens": n, "ttft": round(res["ttft"], 2),
             "prefill_tps": round(n / max(1e-6, res["ttft"]), 1),
             "decode_tps": round(_decode_tps(res), 2), "total_s": round(time.monotonic() - t0, 1)}
        out["long"].append(r)
        print(f"    long {n:>7} tok: prefill {r['ttft']:.1f}s = {r['prefill_tps']:.0f} tok/s, "
              f"then decode {r['decode_tps']:.1f} tok/s", flush=True)
    if out["long"] and out["long"][0].get("prefill_tps"):
        out["prefill"] = out["long"][0]                       # the first format's field
    return out


def _bench_concurrent(port: int, model: str, clients: int, max_tokens: int, extra: dict) -> dict:
    """`clients` requests sent at the same moment (distinct prompts, so no shared prefix): combined output
    tok/s over the wall time from the first send to the last token, each stream's decode rate, first-token waits."""
    import threading
    prompts = list(BENCH_PROMPTS.values())
    res: list = [None] * clients
    gate = threading.Barrier(clients)

    def one(i: int) -> None:
        tag = f"[{os.urandom(4).hex()}] "                 # a new prompt each time: no prefix cache across runs
        gate.wait()
        try:
            res[i] = _stream_chat(port, model, tag + prompts[i % len(prompts)], max_tokens, extra=extra)
        except (RuntimeError, OSError) as e:
            res[i] = e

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
    ttft = sorted(r["ttft"] for r in res)
    return {"clients": clients, "tokens": sum(toks), "wall_s": round(t1 - t0, 2),
            "aggregate_tps": round(sum(toks) / max(1e-6, t1 - t0), 2),
            "per_stream_tps": round(statistics.median(_decode_tps(r) for r in res), 2),
            "slowest_stream_tps": round(min(_decode_tps(r) for r in res), 2),
            "ttft_median": round(statistics.median(ttft), 2), "ttft_max": round(ttft[-1], 2)}


def _bench_concurrency(port: int, model: str, levels: list[int], runs: int, max_tokens: int,
                       thinking: bool) -> list[dict]:
    extra = {} if thinking else NO_THINK
    out = []
    for c in levels:
        rs = []
        for i in range(max(1, runs)):
            r = _bench_concurrent(port, model, c, max_tokens, extra)
            rs.append(r)
            print(f"    {c} at once, run {i + 1}: {r['aggregate_tps']:6.1f} tok/s combined, "
                  f"{r['per_stream_tps']:.1f} per stream (slowest {r['slowest_stream_tps']:.1f}), "
                  f"first token {r['ttft_median']:.2f}s median / {r['ttft_max']:.2f}s max", flush=True)
        med = {k: round(statistics.median(x[k] for x in rs), 2)
               for k in ("aggregate_tps", "per_stream_tps", "slowest_stream_tps", "ttft_median", "ttft_max")}
        out.append({"clients": c, **med, "runs": rs})
    return out


def cmd_benchmark(args):
    reg = _reg()
    keys = [_model_key(reg, x) for x in args.model]
    if args.profile and len(keys) > 1:
        _die("--profile goes with one model; for several models each runs its current profile")
    st = _need_router()
    plan = []                                                  # (key, profile)
    for key in keys:
        m = reg["models"][key]
        for p in args.profile or [st["models"][key]["profile"]]:
            if p not in m["profiles"]:
                _die(f"{key} has no profile {p!r}")
            plan.append((key, p))
    orig = {key: st["models"][key]["profile"] for key in keys}
    results = {}
    try:
        for key, p in plan:
            m = reg["models"][key]
            label = key if len(keys) > 1 else p
            print(f"\n  == {key} / {p} ==")
            cur = (_status() or {}).get("models", {}).get(key, {})
            if not cur.get("enabled"):
                _ctl("enable", model=key, profile=p)
            elif cur.get("profile") != p:
                print(f"    restarting with profile {p}")
                _ctl("restart", model=key, profile=p)
            t0 = time.time()
            _ctl("load", model=key)
            print(f"    loaded ({time.time() - t0:.0f}s)")
            ctx = next((e.get("context_length") for e in _models_doc().get("data", [])
                        if e.get("id") == sr.model_names(key, m)[0]), None)
            par = (_status() or {}).get("models", {}).get(key, {})
            par = {"asked": par.get("parallel_running") or par.get("parallel"),
                   "engine": (par.get("live") or {}).get("parallel")}
            print(f"    requests at once: {par['asked']}" + (f" (engine took {par['engine']})" if par["engine"] else ""))
            try:
                name = sr.model_names(key, m)[0]
                if args.no_decode:
                    for i in range(args.warmup):
                        _stream_chat(m["port"], name, BENCH_PROMPTS["chat"], 64, extra={} if args.thinking else NO_THINK)
                    results[label] = {"classes": {}, "long": []}
                else:
                    results[label] = _bench_one(m["port"], name, args.runs, args.warmup, args.max_tokens,
                                                args.prompt_tokens, args.thinking, ctx, args.long_max_tokens)
                if args.concurrency:
                    results[label]["concurrency"] = _bench_concurrency(m["port"], name, args.concurrency, args.runs,
                                                                       args.max_tokens, args.thinking)
                results[label].update({"model": key, "profile": p, "context": ctx, "parallel": par})
            except (RuntimeError, OSError) as e:
                print(f"    FAILED: {e}")
                results[label] = {"model": key, "profile": p, "context": ctx, "error": str(e)}
    finally:
        for key, p0 in orig.items():
            cur = (_status() or {}).get("models", {}).get(key, {}).get("profile")
            if cur and cur != p0:
                print(f"\n  back to profile {p0} for {key}")
                _ctl("restart", model=key, profile=p0)
    if not args.no_decode:
        print(f"\n  decode tok/s (median of {args.runs}, {args.max_tokens} tokens"
              f"{', thinking on' if args.thinking else ', temperature 0, thinking off'})")
        print(f"  {'':<16} {'context':>8} {'code':>7} {'chat':>7} {'agent':>7}")
        for lab, r in results.items():
            c = r.get("classes", {})
            print(f"  {lab:<16} {r.get('context') or '?':>8} " + " ".join(f"{c.get(k, 0):>7.1f}" for k in BENCH_PROMPTS)
                  + (f"   ERROR {r['error']}" if r.get("error") else ""))
    if args.concurrency:
        print(f"\n  requests at once ({args.max_tokens} tokens each, median of {max(1, args.runs)}): "
              "combined tok/s / per stream / first token median")
        print(f"  {'':<16} {'at once':>7} " + " ".join(f"{str(c) + ' clients':>24}" for c in args.concurrency))
        for lab, r in results.items():
            cells = []
            for c in args.concurrency:
                x = next((y for y in r.get("concurrency", []) if y["clients"] == c), None)
                cells.append("-" if not x else
                             f"{x['aggregate_tps']:.0f} / {x['per_stream_tps']:.0f} / {x['ttft_median']:.1f}s")
            print(f"  {lab:<16} {str((r.get('parallel') or {}).get('asked') or '?'):>7} "
                  + " ".join(f"{c:>24}" for c in cells) + (f"   ERROR {r['error']}" if r.get("error") else ""))
    if args.prompt_tokens:
        print(f"\n  long prompts: prefill tok/s (time to first token) / decode tok/s after it ({args.long_max_tokens} tokens)")
        print(f"  {'':<16} " + " ".join(f"{('~' + _k(w)):>24}" for w in args.prompt_tokens))
        for lab, r in results.items():
            cells = []
            for w in args.prompt_tokens:
                x = next((y for y in r.get("long", []) if y["want"] == w), None)
                cells.append("-" if not x else "n/a" if x.get("skipped") else
                             f"{x['prefill_tps']:.0f} ({x['ttft']:.0f}s) / {x['decode_tps']:.1f}")
            print(f"  {lab:<16} " + " ".join(f"{c:>24}" for c in cells))
    os.makedirs(sr.BENCH_DIR, exist_ok=True)
    path = os.path.join(sr.BENCH_DIR, f"{'+'.join(keys)}-{time.strftime('%Y%m%d-%H%M%S')}.json")
    sr.write_json(path, {"models": keys, "time": int(time.time()), "runs": args.runs, "max_tokens": args.max_tokens,
                         "prompt_tokens": args.prompt_tokens, "long_max_tokens": args.long_max_tokens,
                         "concurrency": args.concurrency,
                         "results": results})
    _chown_run_user(path)
    print(f"\n  saved {path}")


def _k(n: int) -> str:
    return f"{n // 1000}K" if n >= 1000 else str(n)


def _models_doc() -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{_router_port()}/v1/models", headers=_api_headers())
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return {}


# =============================================================================
# LOGS / DOCTOR / API TESTER
# =============================================================================
def cmd_logs(args):
    if args.model == "router":
        path = sr.ROUTER_LOG
    else:
        reg = _reg()
        key = _model_key(reg, args.model)
        path = sr.engine_log_path(key) if args.engine else sr.frontend_log_path(key)
    if not os.path.exists(path):
        _die(f"no log yet: {path}")
    os.execvp("tail", ["tail", "-n", str(args.lines)] + (["-F"] if args.follow else []) + [path])


def _can_read_as_run_user(path: str, execute: bool = False) -> bool:
    flag = "-x" if execute else "-r"
    return subprocess.run(["runuser", "-u", sr.RUN_USER, "--", "test", flag, path]).returncode == 0


def cmd_doctor(args):
    ok_all = True

    def chk(ok: bool, msg: str, fix: str = ""):
        nonlocal ok_all
        ok_all &= ok
        print(f"  [{'ok' if ok else '!!'}] {msg}" + (f"\n        -> {fix}" if fix and not ok else ""))

    try:
        reg = sr.load_registry()
        chk(True, f"registry {sr.REGISTRY_FILE}")
    except sr.RegistryError as e:
        chk(False, f"registry: {e}", "strata_manager.py init")
        return
    try:
        pwd.getpwnam(sr.RUN_USER)
        chk(True, f"service account {sr.RUN_USER}")
    except KeyError:
        chk(False, f"no account {sr.RUN_USER}")
    for k, e in reg["engines"].items():
        chk(_can_read_as_run_user(e["python"], True), f"engine {k}: {e['python']} runs as {sr.RUN_USER}")
        srv = [x for x in (e["server"] if isinstance(e["server"], list) else [e["server"]]) if x.endswith(".py")]
        for s in srv:
            p = s if os.path.isabs(s) else os.path.join(e.get("cwd") or "", s)
            chk(_can_read_as_run_user(p), f"engine {k}: {p} readable")
        if e.get("cwd"):
            chk(_can_read_as_run_user(e["cwd"], True), f"engine {k}: cwd {e['cwd']}")
    for k, m in reg["models"].items():
        for pn in m["profiles"]:
            try:
                cfg = sr.build_run_config(k, m, pn, sr.router_settings(reg)["allowed_hosts"], reg=reg)
            except sr.RegistryError as ex:
                chk(False, f"{k}/{pn}: {ex}")
                continue
            paths = [cfg.get("exe"), cfg.get("tokenizer")]
            a = cfg.get("args") or []
            for i, x in enumerate(a):
                if x.startswith("--") and i + 1 < len(a) and a[i + 1].startswith("/"):
                    paths.append(a[i + 1])
            bad = [p for p in paths if p and not _can_read_as_run_user(p)]
            chk(not bad, f"{k}/{pn}: engine, tokenizer and {len(paths) - 2} files readable by {sr.RUN_USER}",
                "missing/unreadable: " + ", ".join(bad))
    a, e = _unit_state()
    chk(e == "enabled", f"{UNIT_NAME} enabled at boot ({e})", "strata_manager.py router install")
    chk(a == "active", f"{UNIT_NAME} running ({a})", f"journalctl -u {UNIT_NAME}")
    stale = _install_stale()
    chk(not stale, f"installed router in {INSTALL_DIR} matches this checkout",
        f"{', '.join(stale)} differ: strata_manager.py router install")
    st = _status()
    chk(st is not None, f"router answering on :{_router_port(reg)}")
    if st:
        for k, m in st["models"].items():
            if m["enabled"]:
                chk(m["listening"], f"{k}: listening on :{m['port']}", m.get("listen_error") or "")
                if m.get("error"):
                    chk(False, f"{k}: last error: {m['error'][:200]}")
    tok_owner = None
    try:
        tok_owner = pwd.getpwuid(os.stat(sr.CONTROL_TOKEN_FILE).st_uid).pw_name
        mode = os.stat(sr.CONTROL_TOKEN_FILE).st_mode & 0o777
        chk(mode == 0o600, f"control token {sr.CONTROL_TOKEN_FILE} mode {mode:o} owner {tok_owner}")
    except OSError:
        chk(st is None, "control token present (the router writes it at start)")
    if _key_required(reg):
        for f, what in ((sr.API_KEYS_FILE, "client API keys"), (sr.BACKEND_KEY_FILE, "backend key")):
            try:
                kst = os.stat(f)
                kown = pwd.getpwuid(kst.st_uid).pw_name
                chk(kst.st_mode & 0o777 == 0o600 and kown == sr.RUN_USER,
                    f"{what} {f} mode {kst.st_mode & 0o777:o} owner {kown}")
            except OSError:
                chk(False, f"{what} {f} present", "the router writes it at start")
        chk(bool(sr.load_api_keys()), "at least one client API key", "`strata_manager.py apikey new NAME`")
        if st:
            chk(bool(st["router"].get("api_key")), "router requires the API key",
                "it started without one: strata_manager.py router restart")
            for port in [_router_port(reg)] + [m["port"] for m in st["models"].values() if m["listening"]]:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=b"{}",
                                             headers={"Content-Type": "application/json"})
                try:
                    urllib.request.urlopen(req, timeout=5).close()
                    code = 200
                except urllib.error.HTTPError as ex:
                    code = ex.code
                except OSError:
                    code = 0
                chk(code == 401, f":{port} refuses a request without the key", f"got HTTP {code}")
    gs = _query_gpus()
    chk(bool(gs), f"nvidia-smi sees {len(gs)} GPU(s)")
    if gs and st and not st["router"]["owner"]:
        busy = [g for g in gs if g["used_mb"] > 1500]
        chk(not busy, "GPUs free while no model is loaded",
            "something else holds them (Unsloth Studio?): " + ", ".join(f"GPU{g['index']} {g['used_mb']} MiB" for g in busy))
    lab_conflicts = []
    used = {m["port"] for m in reg["models"].values()} | {m["backend_port"] for m in reg["models"].values()}
    used.add(_router_port(reg))
    for path in os.environ.get("STRATA_MGR_LAB_SCRIPTS", "").replace(",", " ").split():
        port = next((p for p in sorted(used) if _mentions_port(path, p)), None)
        if port:
            lab_conflicts.append(f"{path} uses :{port}")
    if os.environ.get("STRATA_MGR_LAB_SCRIPTS"):
        chk(not lab_conflicts, "lab scripts stay off the router's ports", "; ".join(lab_conflicts))
    chk(not _unsafe_source(), f"this checkout ({HERE}) is root's alone", "; ".join(_unsafe_source()))
    print("\n  " + ("all good" if ok_all else "some checks failed"))


def _mentions_port(path: str, port: int) -> bool:
    """A lab script (STRATA_MGR_LAB_SCRIPTS in local.env) that would start a server on a router port."""
    try:
        with open(path) as f:
            code = [ln for ln in f if not ln.lstrip().startswith("#")]
    except OSError:
        return False
    return any(re.search(rf"(?<!\d){port}(?!\d)", ln) for ln in code)


def _seed_api_tester(reg: dict, force: bool = False) -> None:
    """The api_tester endpoints: the router port and every model's port."""
    if os.path.exists(API_TESTER_CFG) and not force:
        return
    doc = sr.read_json(API_TESTER_CFG, {}) or {}
    rs = sr.router_settings(reg)
    keys = sr.load_api_keys() if rs["require_api_key"] else []
    auth = keys[0]["key"] if keys else ""
    eps = [{"name": f"Strata router :{rs['port']} (model by name)", "url": f"http://localhost:{rs['port']}/v1",
            "auth": auth}]
    for k, m in reg["models"].items():
        eps.append({"name": f"{m.get('name', k)} :{m['port']}", "url": f"http://localhost:{m['port']}/v1",
                    "auth": auth})
    keep = [e for e in doc.get("endpoints", []) if not str(e.get("name", "")).startswith(("Strata", "DeepSeek",
                                                                                          "GLM", "Qwen3.8"))]
    doc = {"test_prompt": doc.get("test_prompt") or "what is a buffer overflow", "endpoints": eps + keep}
    sr.write_json(API_TESTER_CFG, doc, mode=0o600)


# -------------------------------------------------------------- API keys
def _save_keys(keys: list[dict]) -> None:
    sr.save_api_keys(keys)
    _chown_run_user(sr.API_KEYS_FILE)


def _key_usage() -> dict:
    """Usage per key id: live from the router, else what it last saved."""
    st = _status(timeout=2)
    if st is not None:
        return {k["id"]: k for k in st.get("api_keys") or []}
    return sr.read_json(sr.KEY_USAGE_FILE, {}) or {}


def _ago(ts) -> str:
    return "never" if not ts else f"{_fmt_secs(max(0, time.time() - ts))} ago"


def _key_line(k: dict, u: dict) -> str:
    req = u.get("requests") or 0
    ip = f" from {u['last_ip']}" if u.get("last_ip") else ""
    return (f"{k['name']:<18} {sr.mask_key(k['key']):<20} used {_ago(u.get('last_used')):<12}"
            f"{req:>7} req{ip}")


def _public_host(reg: dict) -> str:
    """The name to show in client snippets: $STRATA_MGR_PUBLIC_HOST, router.allowed_hosts[0], the LAN IP's
    DNS name, or the IP."""
    if os.environ.get("STRATA_MGR_PUBLIC_HOST"):
        return os.environ["STRATA_MGR_PUBLIC_HOST"]
    names = sr.router_settings(reg).get("allowed_hosts") or []
    if names:
        return names[0]
    ip = _lan_ip()
    try:
        return (socket.gethostbyaddr(ip)[0] if ip else socket.gethostname()).lower()
    except OSError:
        return ip or socket.gethostname()


def _print_client_setup(reg: dict, key: str) -> None:
    host = _public_host(reg)
    rp = _router_port(reg)
    ports = ", ".join(f":{m['port']} {k}" for k, m in reg["models"].items())
    print(f"""  Base URL     http://{host}:{rp}/v1   ("model" picks: {', '.join(sr.model_names(k, m)[0] for k, m in reg['models'].items())})
               one model per port: {ports}   (any host name works with a key)
  Header       Authorization: Bearer {key}
          or   x-api-key: {key}

  OpenAI SDKs / most tools
    OPENAI_BASE_URL=http://{host}:{rp}/v1  OPENAI_API_KEY={key}
  Claude Code / Anthropic SDKs (Anthropic /v1/messages)
    ANTHROPIC_BASE_URL=http://{host}:{rp}  ANTHROPIC_API_KEY={key}
  curl
    curl http://{host}:{rp}/v1/chat/completions -H 'Authorization: Bearer {key}' \\
      -H 'Content-Type: application/json' -d '{{"model": "deepseek", "messages": [{{"role": "user", "content": "hi"}}]}}'
  Web chat     http://{host}:<model port>/  asks for the key once.""")


def _sync_api_testers(old: str, new: str) -> None:
    """The API tester configs that carry a revoked key get the first remaining one."""
    for path in (API_TESTER_CFG, os.path.expanduser("~/.api_tester.json")):
        doc = sr.read_json(path, None)
        if not isinstance(doc, dict):
            continue
        hit = False
        for e in doc.get("endpoints") or []:
            if isinstance(e, dict) and e.get("auth") == old:
                e["auth"], hit = new, True
        if hit:
            sr.write_json(path, doc, mode=0o600)
            print(f"  updated {path}")


def cmd_apikey(args):
    """List, show, create, rename or revoke the clients' API keys. The router re-reads them: no restart."""
    reg = _reg()
    if not _key_required(reg):
        print("  The router runs without keys (router.require_api_key is false in the registry).")
        return
    act, name, new_name = args.action or "list", (args.name or "").strip(), (args.new_name or "").strip()
    keys = sr.load_api_keys()
    if act == "list":
        usage = _key_usage()
        print(f"  {len(keys)} client API key(s) in {sr.API_KEYS_FILE}\n")
        for k in keys:
            print(f"  {_key_line(k, usage.get(sr.key_id(k['key']), {}))}")
        print("\n  apikey show NAME | new NAME | rename NAME NEW | revoke NAME   (no restart needed)")
        return
    if act == "new":
        if not sr.valid_key_name(name):
            _die("name the key after who uses it: letters, digits, space . _ @ - (up to 40), e.g. `apikey new analyst`")
        if sr.find_api_key(keys, name):
            _die(f"there is already a key named {name!r}")
        k = {"name": name, "key": sr.new_api_key(), "created": time.strftime("%Y-%m-%d %H:%M")}
        _save_keys(keys + [k])
        print(f"  New key {name!r} (works now):\n\n    {k['key']}\n")
        _print_client_setup(reg, k["key"])
        return
    if not name:
        _die(f"apikey {act} NAME (`apikey` lists them)")
    k = sr.find_api_key(keys, name)
    if k is None:
        _die(f"no key {name!r}; there are: {', '.join(x['name'] for x in keys)}")
    if act == "show":
        u = _key_usage().get(sr.key_id(k["key"]), {})
        print(f"  {k['name']}   created {k.get('created', '?')}   id {sr.key_id(k['key'])}   "
              f"{u.get('requests') or 0} requests, last {_ago(u.get('last_used'))}"
              + (f" from {u['last_ip']}" if u.get("last_ip") else "") + f"\n\n    {k['key']}\n")
        _print_client_setup(reg, k["key"])
    elif act == "rename":
        if not sr.valid_key_name(new_name):
            _die("apikey rename NAME NEW: letters, digits, space . _ @ - (up to 40)")
        other = sr.find_api_key(keys, new_name)
        if other is not None and other is not k:
            _die(f"there is already a key named {new_name!r}")
        k["name"] = new_name
        _save_keys(keys)
        print(f"  Renamed {name!r} -> {new_name!r} (the key itself is unchanged).")
    elif act == "revoke":
        rest = [x for x in keys if x is not k]
        if not rest:
            _die("that is the last key: make another first (`apikey new NAME`), then revoke this one")
        _save_keys(rest)
        print(f"  Revoked {k['name']!r}: requests with it get 401 from now on.")
        _sync_api_testers(k["key"], rest[0]["key"])


# =============================================================================
# UPDATE (pull a new version of this code, check it, install it)
# =============================================================================
def _purge_bytecode() -> None:
    """Drop the checkout's __pycache__ after git moved it. A .pyc records its source's size and mtime in whole
    seconds, so a file git rewrites within the same second at the same size (PARALLEL_MAX = 8 -> 3) would
    keep running the old code, even after a rollback."""
    for d in (os.path.join(HERE, "__pycache__"), os.path.join(HERE, "tests", "__pycache__")):
        shutil.rmtree(d, ignore_errors=True)


def _run_tests() -> bool:
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_MGR_")}
    env["STRATA_MGR_ENV_FILE"] = os.devnull         # the tests build their own sandbox; never the site's
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-q"], cwd=HERE, env=env,
                       capture_output=True, text=True)
    tail = [ln for ln in (r.stderr or r.stdout).strip().splitlines() if ln.strip()][-2:]
    print("  tests: " + ("passed" if r.returncode == 0 else "FAILED") + "".join(f"\n    {ln}" for ln in tail))
    return r.returncode == 0


def _registry_ok_with_checkout() -> bool:
    """The site's registry still loads with the code now in the checkout (a fresh interpreter)."""
    r = subprocess.run([sys.executable, "-B", "-c", "import strata_registry as sr; sr.load_registry()"], cwd=HERE,
                       capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    if r.returncode:
        print(f"  the new code refuses {sr.REGISTRY_FILE}:\n    {(r.stderr.strip().splitlines() or ['?'])[-1]}")
    return r.returncode == 0


def cmd_update(args):
    """Fast-forward this checkout to its upstream (or --ref), check it, and optionally reinstall the router."""
    if not os.path.isdir(os.path.join(HERE, ".git")):
        _die(f"{HERE} is not a git checkout: clone the repository and run it from there (README: Updating)")
    bad = _unsafe_source()
    if bad:
        _die("this checkout can be written by others: " + "; ".join(bad))
    if _git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        _die("the checkout has local edits: commit or stash them first (`git -C " + HERE + " status`)")
    verify = args.verify or os.environ.get("STRATA_MGR_UPDATE_VERIFY", "") not in ("", "0", "no", "false")
    print(f"  checkout {HERE}: {_code_version()}")
    r = _git("fetch", "--tags", "--prune", args.remote)
    if r.returncode:
        _die(f"git fetch {args.remote}: {r.stderr.strip()}")
    if args.ref:
        target = args.ref
    else:
        up = _git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
        if up.returncode:
            _die("this branch has no upstream: `update --ref v1.2.0` (a tag) or set one with "
                 "`git branch --set-upstream-to origin/main`")
        target = up.stdout.strip()
    new = _git("rev-parse", "--verify", "--quiet", f"{target}^{{commit}}").stdout.strip()
    if not new:
        _die(f"no such commit, tag or branch: {target}")
    old = _git("rev-parse", "HEAD").stdout.strip()
    if verify:
        is_tag = _git("rev-parse", "--verify", "--quiet", f"refs/tags/{target}").returncode == 0
        v = _git("verify-tag", target) if is_tag else _git("verify-commit", new)
        if v.returncode:
            _die(f"signature check of {target} failed (--verify / STRATA_MGR_UPDATE_VERIFY):\n    "
                 + (v.stderr.strip() or "unsigned"))
        print(f"  signature of {target}: good")
    if new == old:
        print("  already up to date")
    else:
        back = bool(args.ref) and _git("merge-base", "--is-ancestor", new, old).returncode == 0
        if not back and _git("merge-base", "--is-ancestor", old, new).returncode:
            _die(f"{target} is not ahead of this checkout (history was rewritten, or you are ahead of it): "
                 "not updating. Look with `git log --oneline --graph HEAD " + target + "`")
        log_ = _git("log", "--oneline", "--no-decorate",
                    f"{new}..{old}" if back else f"{old}..{new}").stdout.strip().splitlines()
        print(f"  going BACK to {target}: {len(log_)} commit(s) undone:" if back
              else f"  {len(log_)} new commit(s) in {target}:")
        for ln in log_[:30]:
            print(f"    {ln}")
        stat = _git("diff", "--stat", old, new).stdout.strip().splitlines()
        if stat:
            print(f"  {stat[-1].strip()}")
        if args.check:
            print("  (--check: nothing changed)")
            return
        r = _git("merge", "--ff-only", new) if not args.ref else _git("checkout", "--quiet", "--detach", new)
        if r.returncode:
            _die(f"git: {r.stderr.strip()}")
        _purge_bytecode()
        ok = (args.no_test or _run_tests()) and _registry_ok_with_checkout()
        if not ok:
            _git("checkout", "--quiet", old) if args.ref else _git("reset", "--quiet", "--keep", old)
            _purge_bytecode()
            _die(f"the update did not pass its checks: back on {old[:7]}, nothing installed")
        print(f"  now at {_code_version()}")
    stale = _install_stale()
    if not stale:
        print("  the installed router already runs this code")
        return
    if not args.install:
        print(f"  router code changed ({', '.join(stale)}): `strata_manager.py router install` restarts it with "
              "this version (the loaded model reloads on its next request)")
        return
    cmd_router(argparse.Namespace(action="install", lines=0, follow=False))


# =============================================================================
# ENGINES (versions upstream, staged updates)
# =============================================================================
_ENGINE_STATE = {"current": ("up to date", _C_GREEN), "update": ("UPDATE", _C_YELLOW),
                 "staged": ("staged", _C_CYAN), "held": ("held", _C_DIM),
                 "replaced": ("replaced", _C_DIM),
                 "unknown": ("unknown", _C_DIM), "untracked": ("no source", _C_DIM)}


def _engine_rows(refresh: bool = False) -> list[dict]:
    reg = _reg()
    try:
        cache = se.check(reg, refresh=refresh)
    except OSError:
        cache = None
    return se.report(reg, cache)


def _engines_table(rows: list[dict]) -> None:
    print(f"  {'engine':<16} {'running':<12} {'latest':<12} {'state':<11} models")
    for r in rows:
        label, col = _ENGINE_STATE[r["state"]]
        used = ", ".join(r["used_by"]) or "(unused)"
        print(f"  {r['engine']:<16} {r['running'] or '-':<12} {r['latest'] or '-':<12} "
              f"{_c(f'{label:<11}', col) if col else f'{label:<11}'} {used}"
              + (" [local patches]" if r["dirty"] else ""))
        if r["note"]:
            print(f"  {'':<16} {_c(r['note'], _C_DIM)}")


def _after_engine_change(models: list[str], restart: bool) -> None:
    st = _status(timeout=3)
    if st is None:
        print("  the router is not running: it uses the new setup when it starts")
        return
    notes = _ctl("reload").get("notes") or []
    print("  router reloaded the registry" + "".join(f"\n  - {n}" for n in notes))
    loaded = [m for m in models if st["models"].get(m, {}).get("state") in ("loaded", "loading")]
    for m in loaded:
        if restart:
            _ctl("restart", model=m)
            print(f"  {m}: restarted on the new engine")
        else:
            print(f"  {m} is loaded and keeps the old engine until it restarts (`restart {m}`, or --restart)")


def cmd_engines(args):
    """What each engine runs vs its GitHub upstream; stage, promote and roll back engine updates."""
    act = args.action or "list"
    if act in ("list", "check"):
        rows = _engine_rows(refresh=(act == "check" or args.refresh))
        _engines_table(rows)
        cache = sr.read_json(se.CACHE_FILE, {}) or {}
        when = max((c.get("checked", 0) for c in cache.values()), default=0)
        print(f"\n  checked {_ago(when)} (`engines check` asks GitHub now)")
        if any(r["state"] == "update" and r["used_by"] for r in rows):
            print("  update: `engines stage ENGINE` builds it beside the running one; nothing changes until "
                  "`engines promote`")
        return
    reg = _reg()
    try:
        if act == "stage":
            if not args.names:
                _die("engines stage ENGINE [--to TAG]")
            se.stage(reg, args.names[0], to=args.to or "", force=args.force)
            _chown_run_user(sr.REGISTRY_FILE)
        elif act == "promote":
            if len(args.names) != 2:
                _die("engines promote OLD NEW [--models a,b] [--restart]")
            models = [m.strip() for m in (args.models or "").split(",") if m.strip()] or None
            moved = se.promote(reg, args.names[0], args.names[1], models=models, force=args.force)
            _chown_run_user(sr.REGISTRY_FILE)
            _chown_run_user(sr.CONFIG_DIR)
            _after_engine_change(moved, args.restart)
            print("  check it: `strata_manager.py test MODEL` / `benchmark MODEL`; undo: `engines rollback MODEL`")
        elif act == "rollback":
            names = args.names or [m for m, md in reg["models"].items() if md.get(se.PREV_KEY)]
            if not names:
                _die("no promoted model to roll back")
            done = se.rollback(reg, [_model_key(reg, n) for n in names])
            _chown_run_user(sr.REGISTRY_FILE)
            _after_engine_change(done, args.restart)
    except (se.EngineError, sr.RegistryError, OSError) as e:
        _die(str(e))


def _tui_act_engines(stdscr):
    import curses
    tui.shell_out(stdscr, [sys.executable, os.path.abspath(__file__), "engines", "check"], pause_after=False)
    while True:
        rows = _engine_rows()
        items = []
        for r in rows:
            label, col = _ENGINE_STATE[r["state"]]
            txt = (f"{r['engine']:<16} {r['running'] or '-':<11} -> {r['latest'] or '-':<11} {label:<10} "
                   f"{', '.join(r['used_by']) or '(unused)'}")
            items.append((txt, curses.color_pair(col) | (curses.A_BOLD if r["state"] == "update" else 0)))
        promoted = [m for m, md in _reg()["models"].items() if md.get(se.PREV_KEY)]
        items.append((f"Roll back a promotion ({len(promoted)} promoted model(s))", curses.A_DIM if not promoted else 0))
        i = tui.select(stdscr, "Engines: running version vs GitHub (Enter on an engine to update it)", items)
        if i < 0:
            return
        if i == len(rows):
            if not promoted:
                continue
            j = tui.select(stdscr, "Roll back which model?", [(m, 0) for m in promoted])
            if j >= 0 and tui.confirm(stdscr, f"Put {promoted[j]} back on its previous engine?", default=True):
                tui.shell_out(stdscr, [sys.executable, os.path.abspath(__file__), "engines", "rollback",
                                       promoted[j]])
            continue
        r = rows[i]
        staged = [k for k, e in _reg()["engines"].items() if (e.get("staged") or {}).get("from") == r["engine"]]
        acts = []
        if r["state"] in ("update", "held"):
            acts.append((f"Stage {r['latest']} beside {r['running']} (download, build; nothing serves it yet)",
                         "stage"))
        for k in staged:
            acts.append((f"Promote: move {', '.join(r['used_by']) or 'its models'} to {k}", f"promote:{k}"))
        if not acts:
            tui.pause(stdscr, f"{r['engine']}: {_ENGINE_STATE[r['state']][0]}"
                      + (f" ({r['note']})" if r["note"] else "") + ". Press Enter ...")
            continue
        j = tui.select(stdscr, f"{r['engine']}: {r['running']} -> {r['latest']}", [(a, 0) for a, _ in acts])
        if j < 0:
            continue
        what = acts[j][1]
        if what == "stage":
            argv = ["engines", "stage", r["engine"]] + (["--force"] if r["state"] == "held" else [])
            ask = (f"{r['engine']} is held ({r['note']}). Stage {r['latest']} anyway?" if r["state"] == "held" else
                   f"Stage {r['latest']}: download and build it beside {r['running']} (nothing that serves changes)?")
            if not tui.confirm(stdscr, ask, default=False):
                continue
        else:
            if not tui.confirm(stdscr, f"Move {', '.join(r['used_by'])} to {what[8:]}? A loaded model is restarted "
                                       "(it reloads on the new engine).", default=False):
                continue
            argv = ["engines", "promote", r["engine"], what[8:], "--restart"]
        tui.shell_out(stdscr, [sys.executable, os.path.abspath(__file__), *argv])


def _lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))           # no packet is sent; picks the outgoing interface
            return s.getsockname()[0]
    except OSError:
        return ""


def cmd_api_tester(args):
    _seed_api_tester(_reg())
    os.execvp("bash", ["bash", API_TESTER])


# =============================================================================
# TUI
# =============================================================================
def _tui_pick_model(stdscr, title: str, *, enabled_only=False, st: dict | None = None):
    import curses
    st = st or _status()
    reg = _reg()
    keys, items = [], []
    for k, m in reg["models"].items():
        sm = (st or {}).get("models", {}).get(k, {})
        if enabled_only and not sm.get("enabled"):
            continue
        state = sm.get("state", "?")
        attr = curses.color_pair(STATE_COLORS.get(state, 0)) if STATE_COLORS.get(state) else 0
        items.append((f"{m.get('name', k):<25} :{m['port']}  {state:<11} {sm.get('profile', '')}", attr))
        keys.append(k)
    if not keys:
        tui.pause(stdscr, "No models. Press Enter ...")
        return None
    i = tui.select(stdscr, title, items)
    return keys[i] if i >= 0 else None


def _tui_pick_profile(stdscr, key: str, title: str):
    reg = _reg()
    m = reg["models"][key]
    st = (_status() or {}).get("models", {}).get(key, {})
    names = list(m["profiles"])
    items = [(f"{'*' if n == st.get('profile') else ' '} {n:<12} {sr.effective_profile(m, n)['desc'][:100]}", 0)
             for n in names]
    start = names.index(st["profile"]) if st.get("profile") in names else 0
    i = tui.select(stdscr, title, items, start=start)
    return names[i] if i >= 0 else None


def _ns(**kw):
    return argparse.Namespace(**kw)


def _tui_router_needed(stdscr) -> bool:
    if _status() is None:
        tui.pause(stdscr, "The router is not running (Router service -> install / start). Press Enter ...")
        return False
    return True


def _tui_act_load(stdscr):
    if not _tui_router_needed(stdscr):
        return
    k = _tui_pick_model(stdscr, "Load which model onto the GPUs? (the current one is unloaded)")
    if k:
        tui.run_cmd(stdscr, cmd_load, _ns(model=k, profile=None, no_wait=False))


def _tui_act_unload(stdscr):
    if not _tui_router_needed(stdscr):
        return
    tui.run_cmd(stdscr, cmd_unload, _ns(model=None, force=False))


def _tui_act_startstop(stdscr):
    if not _tui_router_needed(stdscr):
        return
    st = _status()
    k = _tui_pick_model(stdscr, "Start or stop serving which model?", st=st)
    if not k:
        return
    if st["models"][k]["enabled"]:
        if tui.confirm(stdscr, f"Stop {k}? (unloads it and closes port {st['models'][k]['port']})", default=False):
            tui.run_cmd(stdscr, cmd_stop, _ns(model=k))
    else:
        p = _tui_pick_profile(stdscr, k, f"Start {k} with which profile?")
        if p:
            tui.run_cmd(stdscr, cmd_start, _ns(model=k, profile=p, load=False))


def _tui_act_profile(stdscr):
    if not _tui_router_needed(stdscr):
        return
    k = _tui_pick_model(stdscr, "Switch the profile of which model?")
    if not k:
        return
    p = _tui_pick_profile(stdscr, k, f"{k}: run with which profile? (restarts its server)")
    if not p:
        return
    load = tui.confirm(stdscr, f"Load {k} ({p}) now?", default=False)
    tui.run_cmd(stdscr, cmd_load if load else cmd_restart,
                _ns(model=k, profile=p, no_wait=False) if load else _ns(model=k, profile=p))


def _tui_act_parallel(stdscr):
    import curses
    reg = _reg()
    st = _status() or {"models": {}, "router": {}}
    dflt = sr.router_settings(reg)["parallel"]
    keys, items = [None], [(f"{'Default for every model':<25} {dflt} at once", curses.A_BOLD)]
    for k, m in reg["models"].items():
        sm = st["models"].get(k) or {}
        prof = sm.get("profile") or m["default_profile"]
        src = sr.parallel_source(reg, k, prof)
        items.append((f"{m.get('name', k)[:25]:<25} {_parallel_cell(reg, k, sm):<38} "
                      f"{'(default)' if src == 'default' else '(' + src + ')'}", 0))
        keys.append(k)
    i = tui.select(stdscr, "Requests at once: which model? (1 = one at a time, the rest queue)", items)
    if i < 0:
        return
    k = keys[i]
    cur = dflt if k is None else sr.parallel_for(reg, k, (st["models"].get(k) or {}).get("profile")
                                                  or reg["models"][k]["default_profile"])
    choices = [(f"{n} at once" + ("   (now)" if n == cur else "") + ("   one at a time" if n == 1 else ""), 0)
               for n in range(1, sr.PARALLEL_MAX + 1)]
    vals: list = list(range(1, sr.PARALLEL_MAX + 1))
    if k is not None and reg["models"][k].get("parallel") is not None:
        choices.append((f"follow the default ({dflt})", curses.A_DIM))
        vals.append("default")
    j = tui.select(stdscr, f"{'Every model' if k is None else k}: how many requests at once? "
                           "(each slot takes VRAM from the expert cache)", choices, start=cur - 1)
    if j < 0:
        return
    now = bool(k and st["router"].get("owner") == k
               and tui.confirm(stdscr, f"{k} is loaded. Restart it now so the change applies? (reloads, ~30-50 s)",
                               default=False))
    if k is None:
        tui.run_cmd(stdscr, cmd_parallel, _ns(model=None, n=None, profile=None, default=vals[j], now=False))
    else:
        tui.run_cmd(stdscr, cmd_parallel, _ns(model=k, n=str(vals[j]), profile=None, default=None, now=now))


def _tui_act_pin(stdscr):
    if not _tui_router_needed(stdscr):
        return
    st = _status()
    k = _tui_pick_model(stdscr, "Keep which model loaded (pin / unpin)?", enabled_only=True, st=st)
    if k:
        tui.run_cmd(stdscr, cmd_keepalive, _ns(model=k, off=st["models"][k]["pinned"], no_load=False))


def _tui_act_hold(stdscr):
    if not _tui_router_needed(stdscr):
        return
    st = _status()
    if st["router"]["hold"]:
        if tui.confirm(stdscr, f"Release the hold ({st['router']['hold']['reason']})?", default=True):
            tui.run_cmd(stdscr, cmd_hold, _ns(off=True, duration="1h", reason="", keep_loaded=False))
        return
    opts = ["30m", "1h", "2h", "4h", "8h"]
    i = tui.select(stdscr, "Hold the GPUs (unload, refuse loads) for how long?", [(o, 0) for o in opts])
    if i >= 0:
        reason = tui.text(stdscr, "Reason (shown to clients): ", default="GPUs lent out")
        tui.run_cmd(stdscr, cmd_hold, _ns(off=False, duration=opts[i], reason=reason, keep_loaded=False))


def _tui_act_test(stdscr):
    if not _tui_router_needed(stdscr):
        return
    k = _tui_pick_model(stdscr, "Test which model? (loads it if needed)", enabled_only=True)
    if k:
        tui.run_cmd(stdscr, cmd_test, _ns(model=k, prompt=None, max_tokens=400))


def _tui_act_bench(stdscr):
    if not _tui_router_needed(stdscr):
        return
    k = _tui_pick_model(stdscr, "Benchmark which model?", enabled_only=True)
    if not k:
        return
    m = _reg()["models"][k]
    names = list(m["profiles"])
    picks = tui.select(stdscr, "Space picks profiles, Enter runs (none = the running one)",
                       [(f"{n:<12} {sr.effective_profile(m, n)['desc'][:90]}", 0) for n in names], multi=True)
    pf = tui.confirm(stdscr, "Also time a ~8K-token prompt (prefill)?", default=False)
    cc = tui.confirm(stdscr, "Also send 1 and 2 requests at once (parallel serving)?", default=False)
    tui.run_cmd(stdscr, cmd_benchmark, _ns(model=[k], profile=[names[i] for i in picks] or None, runs=BENCH_RUNS,
                                           warmup=BENCH_WARMUP, max_tokens=BENCH_MAX_TOKENS,
                                           prompt_tokens=[8000] if pf else [], long_max_tokens=128,
                                           thinking=False, concurrency=[1, 2] if cc else [], no_decode=False))


def _tui_act_settings(stdscr):
    k = _tui_pick_model(stdscr, "Settings of which model?")
    if k:
        p = _tui_pick_profile(stdscr, k, f"{k}: which profile?")
        if p:
            tui.run_cmd(stdscr, cmd_settings, _ns(model=k, profile=p, json=False))


def _tui_act_profiles(stdscr):
    k = _tui_pick_model(stdscr, "Profiles of which model?")
    if not k:
        return
    acts = ["List profiles", "Set the default profile", "Edit the registry in $EDITOR"]
    i = tui.select(stdscr, f"{k}: profiles", [(a, 0) for a in acts])
    if i == 0:
        tui.run_cmd(stdscr, cmd_profiles, _ns(model=k, edit=False, add=None, remove=None, default=None))
    elif i == 1:
        p = _tui_pick_profile(stdscr, k, "Default profile?")
        if p:
            tui.run_cmd(stdscr, cmd_profiles, _ns(model=k, edit=False, add=None, remove=None, default=p))
    elif i == 2:
        tui.run_cmd(stdscr, cmd_profiles, _ns(model=k, edit=True, add=None, remove=None, default=None),
                    pause_after=True)


def _tui_act_groups(stdscr):
    doc = sr.load_groups()
    items, nums = [], []
    for n in range(1, sr.GROUP_SLOTS + 1):
        g = doc["slots"].get(str(n))
        boot = " [boot]" if doc["boot"] == n else ""
        desc = (f"{g.get('name') or '(unnamed)'}{boot}: " + ", ".join(
            x["model"] + ":" + (x.get("profile") or "default") for x in g.get("members", []))) if g else "(empty)"
        items.append((f"{n}. {desc}", 0 if g else _attr_dim()))
        nums.append(n)
    i = tui.select(stdscr, "Groups: which slot?", items)
    if i < 0:
        return
    n = nums[i]
    g = doc["slots"].get(str(n))
    acts = ["Save what is serving now here"] + (["Restore this group", "Start this group at boot",
                                                  "Clear this slot"] if g else [])
    j = tui.select(stdscr, f"Slot {n}", [(a, 0) for a in acts])
    if j == 0:
        name = tui.text(stdscr, "Name: ", default=(g or {}).get("name", ""))
        tui.run_cmd(stdscr, cmd_groups, _ns(action="save", slot=n, name=name, preload=False, wait=True))
    elif j == 1:
        tui.run_cmd(stdscr, cmd_groups, _ns(action="restore", slot=n, name="", preload=False, wait=True))
    elif j == 2:
        tui.run_cmd(stdscr, cmd_autostart, _ns(action="set", slot=n))
    elif j == 3 and tui.confirm(stdscr, f"Clear slot {n}?", default=False):
        tui.run_cmd(stdscr, cmd_groups, _ns(action="clear", slot=n, name="", preload=False, wait=True))


def _attr_dim():
    import curses
    return curses.color_pair(_C_DIM)


def _tui_act_logs(stdscr):
    reg = _reg()
    keys = list(reg["models"])
    items = [("router (swaps, loads, errors)", 0)]
    for k in keys:
        items += [(f"{k}: frontend (requests, load)", 0), (f"{k}: engine", 0)]
    i = tui.select(stdscr, "Which log?", items)
    if i < 0:
        return
    if i == 0:
        path = sr.ROUTER_LOG
    else:
        k = keys[(i - 1) // 2]
        path = sr.frontend_log_path(k) if (i - 1) % 2 == 0 else sr.engine_log_path(k)
    if not os.path.exists(path):
        tui.pause(stdscr, f"No log yet ({path}). Press Enter ...")
        return
    tui.shell_out(stdscr, ["less", "+G", path], pause_after=False)


def _tui_act_router(stdscr):
    a, e = _unit_state()
    stale = _install_stale()
    acts = ["Status", "Install / update (copies the router, writes the unit, restarts)", "Restart", "Stop", "Start",
            "Journal (last 100 lines)"]
    i = tui.select(stdscr, f"Router service: {a}, {e}" + (" -- installed copy is STALE" if stale else ""),
                   [(x, 0) for x in acts])
    if i < 0:
        return
    action = ["status", "install", "restart", "stop", "start", "logs"][i]
    if action in ("restart", "stop", "install") and not tui.confirm(
            stdscr, f"{action}: this stops every loaded model. Continue?", default=False):
        return
    if action == "logs":
        tui.shell_out(stdscr, ["journalctl", "-u", UNIT_NAME, "-n", "100", "--no-pager"])
        return
    tui.run_cmd(stdscr, cmd_router, _ns(action=action, lines=100, follow=False))


def _tui_apikey_screen(reg: dict):
    """The API key list: (header, items, keys); usage refreshes live."""
    import curses
    dim = curses.color_pair(_C_DIM)
    keys = sr.load_api_keys()
    usage = _key_usage()
    hdr = [(f"{len(keys)} key(s) in {sr.API_KEYS_FILE}", dim),
           ("Changes apply on the next request; nothing restarts or unloads.", dim),
           ("", 0),
           (f"  {'name':<18} {'key':<20} {'last used':<17}{'requests':>8}  from", curses.A_BOLD)]
    items = []
    for k in keys:
        u = usage.get(sr.key_id(k["key"]), {})
        attr = curses.color_pair(_C_GREEN) if u.get("last_used") and time.time() - u["last_used"] < 3600 else 0
        items.append((_key_line(k, u), attr))
    items += [("+ New key", curses.A_BOLD), ("Client setup (base URLs, env vars, curl)", 0), ("Back", dim)]
    return hdr, items, keys


def _tui_act_apikeys(stdscr):
    import curses
    reg = _reg()
    if not _key_required(reg):
        tui.pause(stdscr, "The router runs without keys (router.require_api_key is false in the registry). "
                          "Press Enter ...")
        return
    sel = 0
    while True:
        hdr, items, keys = _tui_apikey_screen(reg)
        n = len(keys)

        def refresh():
            h2, i2, k2 = _tui_apikey_screen(reg)
            return (h2, i2) if len(k2) == n else (h2, None)
        i = tui.select(stdscr, "API keys", items, header=hdr, refresh_cb=refresh, refresh_ms=5000, start=sel)
        if i < 0 or i == n + 2:
            return
        sel = i
        if i == n:
            name = tui.text(stdscr, "Name for the new key (who or what uses it, e.g. analyst): ")
            if name:
                tui.run_cmd(stdscr, cmd_apikey, _ns(action="new", name=name, new_name=None))
            continue
        if i == n + 1:
            tui.run_cmd(stdscr, lambda: (print("  (use your own key in place of <key>; `show` prints one)\n"),
                                         _print_client_setup(reg, "<key>")))
            continue
        k = keys[i]
        u = _key_usage().get(sr.key_id(k["key"]), {})
        info = [(f"{k['name']}   {sr.mask_key(k['key'])}   id {sr.key_id(k['key'])}", curses.A_BOLD),
                (f"created {k.get('created', '?')}   {u.get('requests') or 0} requests   last used "
                 f"{_ago(u.get('last_used'))}" + (f" from {u['last_ip']}" if u.get("last_ip") else ""), 0)]
        j = tui.select(stdscr, f"Key: {k['name']}", [("Show the full key + client setup", 0), ("Rename", 0),
                                                     ("Revoke", curses.color_pair(_C_RED)), ("Back", 0)],
                       header=info)
        if j == 0:
            tui.run_cmd(stdscr, cmd_apikey, _ns(action="show", name=k["name"], new_name=None))
        elif j == 1:
            new = tui.text(stdscr, f"New name for {k['name']!r}: ")
            if new and new != k["name"]:
                tui.run_cmd(stdscr, cmd_apikey, _ns(action="rename", name=k["name"], new_name=new))
        elif j == 2:
            explain = ["Clients using it get 401 from the next request. " + (
                           f"It was last used {_ago(u.get('last_used'))}"
                           + (f" from {u['last_ip']}." if u.get("last_ip") else ".")
                           if u.get("last_used") else "It has never been used."),
                       "This can't be undone; a new key is a new value."]
            if n == 1:
                tui.pause(stdscr, "That is the last key: make another first. Press Enter ...")
            elif tui.confirm(stdscr, f"Revoke {k['name']!r}?", default=False, explain=explain):
                tui.run_cmd(stdscr, cmd_apikey, _ns(action="revoke", name=k["name"], new_name=None))
                sel = 0


def _tui_act_api_tester(stdscr):
    _seed_api_tester(_reg())
    tui.shell_out(stdscr, ["bash", API_TESTER], pause_after=False)


def _tui_is_active(k: str, m: dict, r: dict) -> bool:
    """A model the header shows: on the GPUs or on its way there/off, busy, pinned or failing."""
    return (r.get("owner") == k or r.get("swapping") == k
            or m["state"] in ("loaded", "loading", "starting", "unloading", "waiting-gpu", "error")
            or bool(m["inflight"] or m["waiting"] or m["pinned"] or m.get("error") or m.get("listen_error")))


def _tui_header(refresh_ms: int) -> list:
    import curses
    dim = curses.color_pair(_C_DIM)
    st = _status(timeout=2)
    ts = time.strftime("%H:%M:%S")
    hdr = []
    if st is None:
        a, e = _unit_state()
        hdr.append((f"Router: NOT RUNNING ({a}, {e})     ⏱ {ts}", curses.A_BOLD | curses.color_pair(_C_RED)))
    else:
        r = st["router"]
        owner = r["owner"] or "none"
        line = [(f"Router :{r['port']}  ", curses.A_BOLD), ("GPU owner: ", dim),
                (owner, curses.A_BOLD | curses.color_pair(_C_GREEN if r["owner"] else _C_DIM))]
        if r["swapping"]:
            line.append((f"  swapping -> {r['swapping']}", curses.color_pair(_C_CYAN)))
        if r["hold"]:
            line.append((f"  HOLD until {time.strftime('%H:%M', time.localtime(r['hold']['until']))}: "
                         f"{r['hold']['reason']}", curses.A_BOLD | curses.color_pair(_C_YELLOW)))
        line.append((f"     ⏱ {ts} · refresh {refresh_ms // 1000}s", dim))
        hdr.append(line)
        try:
            ups = se.pending(sr.load_registry())
        except (sr.RegistryError, OSError):
            ups = []
        if ups:
            hdr.append([("  ⬆ engine update: ", curses.A_BOLD | curses.color_pair(_C_YELLOW)),
                        ("; ".join(f"{u['engine']} {u['running']} -> {u['latest']}" for u in ups), 0),
                        ("  (Engines menu)", dim)])
        active = {k: m for k, m in st["models"].items() if _tui_is_active(k, m, r)}
        if not active:
            hdr.append([("  ○ ", dim), ("no model loaded", dim)])
        for k, m in active.items():
            col = STATE_COLORS.get(m["state"], 0)
            sattr = curses.color_pair(col) | curses.A_BOLD if col else curses.A_BOLD
            dot = "●" if m["state"] == "loaded" else ("◌" if m["state"] in ("loading", "starting", "unloading",
                                                                             "waiting-gpu") else "○")
            row = [("  ", 0), (dot, sattr), (f" {m['name'][:25]:<25} ", 0),
                   (f":{m['port']:<6}", curses.color_pair(_C_CYAN)), (f"{m['state']:<11} ", sattr),
                   (f"{m['profile'][:12]:<12} ", dim)]
            extra = [(f"{_at_once(m)}  ", dim)]
            busy = (m.get("live") or {}).get("slots_busy")
            if m["state"] == "loaded" and busy:
                extra.append((f"{busy} slot(s) busy ", curses.color_pair(_C_CYAN)))
            if m["pinned"]:
                extra.append(("pinned ", curses.color_pair(_C_YELLOW)))
            if m["inflight"] or m["waiting"]:
                extra.append((f"{m['inflight']} run/{m['waiting']} wait ", curses.color_pair(_C_CYAN)))
            live = m.get("live") or {}
            if m["state"] == "loaded" and live.get("state") not in (None, "idle", "unloaded") and live.get("tok_s"):
                extra.append((f"{live['tok_s']:.0f} tok/s ", curses.color_pair(_C_GREEN)))
            elif live.get("last_request", {}).get("decode_tok_s"):
                extra.append((f"last {live['last_request']['decode_tok_s']:.0f} tok/s ", dim))
            if m.get("idle_left_s") is not None:
                extra.append((f"unload in {_fmt_secs(m['idle_left_s'])} ", dim))
            if m["state"] == "waiting-gpu" and m.get("note"):
                extra.append((m["note"][:70], curses.color_pair(_C_YELLOW)))
            if m.get("error"):
                extra.append((f"ERR {m['error'][:70]}", curses.color_pair(_C_RED)))
            if m.get("listen_error"):
                extra.append((f"port busy", curses.color_pair(_C_RED)))
            hdr.append(row + extra)
        rest = [m for k, m in st["models"].items() if k not in active]
        if rest:
            served = sum(1 for m in rest if m["state"] in ("idle", "down"))
            off = sum(1 for m in rest if m["state"] == "off")
            hdr.append([(f"  + {served} more served, unloaded" + (f", {off} stopped" if off else "")
                         + "  (Load / switch model lists them)", dim)])
        tk = st["tokens"]
        tl = [("  tokens in/out  ", dim)]
        for lbl in ("24h", "7d", "30d"):
            v = tk["windows"].get(lbl, [0, 0])
            tl += [(f"{lbl} ", dim), (f"{_fmt_tokens(v[0])}/{_fmt_tokens(v[1])}   ", 0)]
        tl += [("all ", dim), (f"{_fmt_tokens(tk['all'][0])}/{_fmt_tokens(tk['all'][1])}", curses.A_BOLD)]
        hdr.append(tl)
    hdr.append(("", 0))
    gs = _gpu_usage_split()
    if gs:
        hdr.append(("Host (live): memory · compute · temperature · power", curses.A_BOLD))
        for g in gs:
            hdr.append(_gpu_bar_line(g))
    host = _host_usage_split()
    if host:
        hdr.append(_cpu_bar_line(host))
        hdr.append(_mem_bar_line(host))
    hdr.append([("    ", 0), ("█", curses.color_pair(_C_GREEN)), (" strata   ", dim),
                ("█", curses.color_pair(_C_YELLOW)), (" other (Unsloth Studio, ...)   ", dim), ("░", dim), (" free", dim)])
    if _install_stale():
        hdr.append(("  The installed router is older than this checkout: Router service -> Install / update",
                    curses.color_pair(_C_YELLOW)))
    return hdr


def _tui_main(stdscr):
    import curses
    curses.curs_set(0)
    stdscr.keypad(True)
    tui.init_colors()
    if tui.too_small(stdscr, min_h=16, min_w=60):
        curses.endwin()
        print("Terminal too small (need 60x16). Use the CLI: python strata_manager.py --help")
        return
    menu = [
        ("Load / switch model", _tui_act_load),
        ("Unload the GPUs", _tui_act_unload),
        ("Switch profile", _tui_act_profile),
        ("Requests at once (parallel)", _tui_act_parallel),
        ("Keep loaded (pin / unpin)", _tui_act_pin),
        ("Hold the GPUs (lend them out)", _tui_act_hold),
        ("Start / stop serving a model", _tui_act_startstop),
        ("Test model", _tui_act_test),
        ("Benchmark", _tui_act_bench),
        ("Settings (command, engine args, env)", _tui_act_settings),
        ("Profiles", _tui_act_profiles),
        ("Groups / boot group", _tui_act_groups),
        ("Token usage", lambda s: tui.run_cmd(s, cmd_tokens, _ns(poll=True))),
        ("View logs", _tui_act_logs),
        ("API keys", _tui_act_apikeys),
        ("API tester", _tui_act_api_tester),
        ("Router service", _tui_act_router),
        ("Engines: versions and updates", _tui_act_engines),
        ("Environment check", lambda s: tui.run_cmd(s, cmd_doctor, None)),
        ("Quit", None),
    ]
    refresh_ms = 3000
    last = 0
    try:                                   # the engine-update flag: ask GitHub (at most every 6 h) off-thread
        import threading
        reg0 = sr.load_registry()
        threading.Thread(target=lambda: se.check(reg0), daemon=True).start()
    except (sr.RegistryError, OSError):
        pass
    while True:
        items = [(label, 0) for label, _ in menu]
        items[-1] = ("Quit", curses.A_DIM)
        idx = tui.select(stdscr, "Strata Service Manager", items, header=_tui_header(refresh_ms),
                         refresh_cb=lambda: (_tui_header(refresh_ms), items), refresh_ms=refresh_ms, start=last)
        if idx == -1 or idx == len(menu) - 1:
            break
        last = idx
        try:
            menu[idx][1](stdscr)
        except SystemExit:
            pass


# =============================================================================
# CLI
# =============================================================================
def main():
    p = argparse.ArgumentParser(
        description="Strata service manager -- switch, pin, hold, test and benchmark the Strata model servers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
The servers are run by the {UNIT_NAME} systemd unit (user {sr.RUN_USER}), which owns
every public port and gives the GPUs to one model at a time; this tool is its client.
Run with no arguments for the TUI. Registry: {sr.REGISTRY_FILE}
""")
    p.add_argument("--version", action="version", version=f"strata-manager {_code_version()}")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("status", help="router, models, GPU owner, tokens")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("list", help="models, their names and profiles")
    s.set_defaults(fn=cmd_list)

    s = sub.add_parser("start", help="serve a model (its port opens; it loads on the first request)")
    s.add_argument("model")
    s.add_argument("--profile")
    s.add_argument("--load", action="store_true", help="load it onto the GPUs now")
    s.set_defaults(fn=cmd_start)
    s = sub.add_parser("stop", help="stop serving a model (unload, close its port)")
    s.add_argument("model")
    s.set_defaults(fn=cmd_stop)
    s = sub.add_parser("stop-all", help="stop serving every model")
    s.set_defaults(fn=cmd_stop_all)
    s = sub.add_parser("restart", help="restart a model's server, optionally with another profile")
    s.add_argument("model")
    s.add_argument("--profile")
    s.set_defaults(fn=cmd_restart)
    s = sub.add_parser("load", help="put a model on the GPUs now (unloads the current one)")
    s.add_argument("model")
    s.add_argument("--profile", help="switch to this profile first")
    s.add_argument("--no-wait", action="store_true")
    s.set_defaults(fn=cmd_load)
    s = sub.add_parser("unload", help="free the GPUs (after the running request)")
    s.add_argument("model", nargs="?")
    s.add_argument("--force", action="store_true", help="do not wait for running requests")
    s.set_defaults(fn=cmd_unload)
    s = sub.add_parser("keepalive", help="pin a model: never idle-unloaded or swapped out")
    s.add_argument("model")
    s.add_argument("--off", action="store_true", help="unpin")
    s.add_argument("--no-load", action="store_true", help="pin without loading it now")
    s.set_defaults(fn=cmd_keepalive)
    s = sub.add_parser("hold", help="lend the GPUs out: unload and refuse loads for a while")
    s.add_argument("--for", dest="duration", default="1h", help="e.g. 30m, 2h (default 1h)")
    s.add_argument("--reason", default="")
    s.add_argument("--off", action="store_true", help="release the hold")
    s.add_argument("--keep-loaded", action="store_true", help="refuse new loads but leave the loaded model")
    s.set_defaults(fn=cmd_hold)

    s = sub.add_parser("profiles", help="list, add, remove, set default, or --edit the registry")
    s.add_argument("model")
    s.add_argument("--default", metavar="PROFILE", help="make this the default profile")
    s.add_argument("--add", metavar="NAME", help="add a profile (extends the default unless --extends/--config)")
    s.add_argument("--extends", metavar="PROFILE")
    s.add_argument("--config", metavar="FILE", help="a base engine run config instead of --extends")
    s.add_argument("--arg", action="append", metavar="--FLAG=VALUE",
                   help="engine argument to set (VALUE empty: a bare switch; none: remove it)")
    s.add_argument("--env", action="append", metavar="NAME=VALUE", help="engine environment (none: remove)")
    s.add_argument("--desc", default="")
    s.add_argument("--force", action="store_true")
    s.add_argument("--remove", metavar="NAME")
    s.add_argument("--edit", action="store_true", help="open the registry in $EDITOR, then reload the router")
    s.set_defaults(fn=cmd_profiles)
    s = sub.add_parser("settings", help="the full command, engine args and env a profile runs with")
    s.add_argument("model")
    s.add_argument("--profile")
    s.add_argument("--json", action="store_true", help="print the run config")
    s.set_defaults(fn=cmd_settings)
    s = sub.add_parser("parallel", help="requests each model runs at once: list | MODEL N [--profile P] | --default N")
    s.add_argument("model", nargs="?")
    s.add_argument("n", nargs="?", help="1..8, or `default` (follow router.parallel)")
    s.add_argument("--profile", help="set it on this profile only")
    s.add_argument("--default", type=int, metavar="N", help="router.parallel: every model without its own")
    s.add_argument("--now", action="store_true", help="also restart a loaded model (it reloads, ~30-50 s)")
    s.set_defaults(fn=cmd_parallel)
    s = sub.add_parser("reload", help="make the router re-read the registry")
    s.set_defaults(fn=cmd_reload)

    s = sub.add_parser("groups", help="save/restore the set of served models (and profiles, pins)")
    s.add_argument("action", nargs="?", default="list", choices=("list", "save", "restore", "show", "clear"))
    s.add_argument("slot", nargs="?", type=int, default=0)
    s.add_argument("--name", default="")
    s.add_argument("--preload", action="store_true", help="save: also load the model that is loaded now")
    s.add_argument("--wait", action=argparse.BooleanOptionalAction, default=True,
                   help="restore: wait for pinned/preloaded models to load")
    s.set_defaults(fn=cmd_groups)
    s = sub.add_parser("autostart", help="which group the router starts at boot")
    s.add_argument("action", nargs="?", default="status", choices=("status", "set", "off"))
    s.add_argument("slot", nargs="?", type=int, default=0)
    s.set_defaults(fn=cmd_autostart)

    s = sub.add_parser("test", help="one streamed request with timing (loads the model if needed)")
    s.add_argument("model")
    s.add_argument("--prompt")
    s.add_argument("--max-tokens", type=int, default=400)
    s.set_defaults(fn=cmd_test)
    s = sub.add_parser("benchmark", help="decode, prefill and long-context tok/s, per profile or across models")
    s.add_argument("model", nargs="+", help="one model (with --profile), or several to compare")
    s.add_argument("--profile", action="append", help="benchmark this profile (repeatable; default: the running one)")
    s.add_argument("--runs", type=int, default=BENCH_RUNS)
    s.add_argument("--warmup", type=int, default=BENCH_WARMUP)
    s.add_argument("--max-tokens", type=int, default=BENCH_MAX_TOKENS)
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
    s = sub.add_parser("tokens", help="tokens served, per model and per window")
    s.add_argument("--poll", action="store_true", help="read the servers' counters first")
    s.set_defaults(fn=cmd_tokens)

    s = sub.add_parser("logs", help="a model's frontend/engine log, or the router's")
    s.add_argument("model", help="model, or 'router'")
    s.add_argument("--engine", action="store_true")
    s.add_argument("-n", "--lines", type=int, default=60)
    s.add_argument("-f", "--follow", action="store_true")
    s.set_defaults(fn=cmd_logs)
    s = sub.add_parser("router", help="the systemd service: install|uninstall|start|stop|restart|status|logs")
    s.add_argument("action", nargs="?", default="status",
                   choices=("install", "uninstall", "start", "stop", "restart", "status", "logs"))
    s.add_argument("-n", "--lines", type=int, default=100)
    s.add_argument("-f", "--follow", action="store_true")
    s.set_defaults(fn=cmd_router)
    s = sub.add_parser("init", help="write a starting registry (the shipped example, or --from FILE)")
    s.add_argument("--from", dest="from_file", metavar="FILE", help="a registry JSON to start from")
    s.add_argument("--force", action="store_true")
    s.add_argument("--force-configs", action="store_true", help="also re-copy the example base configs")
    s.set_defaults(fn=cmd_init)
    s = sub.add_parser("update", help="pull a new version of this code, test it, and (--install) restart on it")
    s.add_argument("--check", action="store_true", help="only show what is new")
    s.add_argument("--ref", metavar="TAG", help="go to this tag/commit instead of the branch's upstream (an older "
                                                "release too: a pinned downgrade)")
    s.add_argument("--remote", default="origin")
    s.add_argument("--verify", action="store_true",
                   help="require a good GPG/SSH signature on the tag or commit (or STRATA_MGR_UPDATE_VERIFY=1)")
    s.add_argument("--install", action="store_true", help="then `router install` if the router code changed")
    s.add_argument("--no-test", action="store_true", help="skip the test suite")
    s.set_defaults(fn=cmd_update)
    s = sub.add_parser("engines", help="engine versions vs GitHub: list | check | stage ENGINE | promote OLD NEW | "
                                       "rollback [MODEL...]")
    s.add_argument("action", nargs="?", default="list", choices=("list", "check", "stage", "promote", "rollback"))
    s.add_argument("names", nargs="*")
    s.add_argument("--to", metavar="TAG", help="stage: this release instead of the latest")
    s.add_argument("--models", metavar="A,B", help="promote: only these models")
    s.add_argument("--force", action="store_true", help="stage a held/older version; promote despite missing files")
    s.add_argument("--restart", action="store_true", help="promote/rollback: restart a loaded model now")
    s.add_argument("--refresh", action="store_true", help="list: ask GitHub now")
    s.set_defaults(fn=cmd_engines)
    s = sub.add_parser("doctor", help="check the install end to end")
    s.set_defaults(fn=cmd_doctor)
    s = sub.add_parser("apikey", help="the clients' API keys: list | show NAME | new NAME | rename NAME NEW | revoke NAME")
    s.add_argument("action", nargs="?", choices=["list", "show", "new", "rename", "revoke"], default="list")
    s.add_argument("name", nargs="?")
    s.add_argument("new_name", nargs="?")
    s.set_defaults(fn=cmd_apikey)
    s = sub.add_parser("api-tester", help="the whiptail API tester, seeded with the router's ports")
    s.set_defaults(fn=cmd_api_tester)

    args = p.parse_args()
    if os.geteuid() != 0:
        _die("run as root (it reads the router's control token and manages the systemd unit)")
    if not args.cmd:
        tui.launch(_tui_main)
        return
    args.fn(args)


if __name__ == "__main__":
    main()
