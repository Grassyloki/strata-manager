"""
strata_registry.py -- the model registry shared by strata_router.py (the
service, running as the `strata` account) and strata_manager.py (the root CLI
and TUI).

Three kinds of things live in the registry (`models.json`):

  engines   how to start one family of OpenAI-compatible frontends: the Python
            that runs it, its `serve/server.py`, the `--engine` it is given and
            which control API it speaks ("strata" or "maya").
  models    one public model: its port, the backend port the router talks to,
            the GPUs it needs, the names a request may use for it, and its
            profiles.
  profiles  one way to run a model: a base run config (the engine JSON every
            frontend takes with --config) plus edits -- argument overrides,
            engine environment, extra frontend flags. A profile may `extends`
            another, so "full quality" is "prod with --experts 6".

Requests at once ("parallel", 1..8): router.parallel (default 4) for every
model, a model's own "parallel" over that, a profile's over both. The Strata
servers take it as the run config's "parallel"; an engine with
"parallel_arg" (Maya) gets that engine flag instead.

Engine defaults: an engine's "default_args" ({"--flag": value}) go into every
run config of that engine whose base config does not set the flag already, so
new profiles get them too; a profile's set_args still win (value null removes
the flag again). Used for KV streaming: Strata v0.2.20 "--kv-resident 32768"
(only the attention's 32K window per slot in VRAM, the rest in pinned RAM),
Maya "--kv-streaming on". strata-dsv41 has no such flag (its KV is tiny).

At launch the router materialises the chosen profile into
`run/<model>.json`: the base config with the edits applied, the engine log
moved into the log folder, and the box's host names added to allowed_hosts
(the router passes the client's Host header through, and the Strata
frontends refuse names they do not know). That file is regenerated on every
start, so edit profiles, not run/.

Standard library only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import secrets
import socket
import time

# =============================================================================
# SETTINGS (environment, then local.env beside this file)
# =============================================================================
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
        if not sep or not key.startswith("STRATA_MGR_"):
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        os.environ.setdefault(key, val)


_load_env_file(ENV_FILE)


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


RUN_USER = _env("STRATA_MGR_USER", "strata")
STRATA_ROOT = _env("STRATA_MGR_ROOT", "/mnt/stor1/strata")
MGR_DIR = _env("STRATA_MGR_DIR", os.path.join(STRATA_ROOT, "manager"))
REGISTRY_FILE = os.path.join(MGR_DIR, "models.json")
CONFIG_DIR = os.path.join(MGR_DIR, "configs")
RUN_DIR = os.path.join(MGR_DIR, "run")
STATE_FILE = os.path.join(MGR_DIR, "state.json")
TOKENS_FILE = os.path.join(MGR_DIR, "tokens.json")
GROUPS_FILE = os.path.join(MGR_DIR, "groups.json")
BENCH_DIR = os.path.join(MGR_DIR, "bench")
CONTROL_TOKEN_FILE = os.path.join(MGR_DIR, "control.token")
API_KEYS_FILE = os.path.join(MGR_DIR, "api_keys.json")   # the clients' named API keys (0600)
LEGACY_API_KEY_FILE = os.path.join(MGR_DIR, "api.key")    # the first format: one key per line
BACKEND_KEY_FILE = os.path.join(MGR_DIR, "backend.key")   # the router -> frontends key (0600)
KEY_USAGE_FILE = os.path.join(MGR_DIR, "key_usage.json")  # per key: requests, last used, from where
LOG_DIR = _env("STRATA_MGR_LOG_DIR", os.path.join(STRATA_ROOT, "logs", "servers"))
RUN_HOME = _env("STRATA_MGR_RUN_HOME", os.path.join(STRATA_ROOT, "home"))
ROUTER_LOG = os.path.join(LOG_DIR, "router.log")

GROUP_SLOTS = 8

# Paths in the registry are relative to MGR_DIR unless absolute.
def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(MGR_DIR, path)


# =============================================================================
# DEFAULTS
# =============================================================================
ROUTER_DEFAULTS = {
    "host": "0.0.0.0",            # every public listener (the router port and each model's)
    "port": 10100,                # the router port: picks the model from the request's "model"
    "backend_host": "127.0.0.1",  # where the frontends listen; only the router talks to them
    "idle_unload_s": 300,         # unload the GPU owner after this long without a request (0 = never)
    "swap_grace_s": 60,           # the owner keeps taking new requests this long after it loaded,
                                  # even while another model waits; then it drains and hands over
    "gpu_wait_s": 1800,           # wait this long for someone else (Unsloth Studio) to free the GPUs
    "gpu_free_mib": 1500,         # a GPU counts as free below this much used memory
    "queue_timeout_s": 3600,      # a request waits at most this long for its model
    "load_timeout_s": 1800,       # a model must load within this
    "unload_wait_s": 600,         # how long an unload waits for a running turn before killing
    "fail_backoff_s": 30,         # after a failed load, refuse that model this long
    "default_model": "",          # router port: the model for a request that names none
    "require_api_key": True,      # every API request needs a client key from api_keys.json (Bearer or x-api-key)
    "allowed_hosts": [],          # without a key: extra DNS names clients use (the DNS-rebinding check)
    "parallel": 4,                # requests each model's engine runs at once (1 = one at a time); a model's or a
                                  # profile's own "parallel" wins
}

PARALLEL_MAX = 8                  # the engines' own limit (Strata --batch, DeepSeek/Maya --parallel)

API_KINDS = ("strata", "maya")


class RegistryError(Exception):
    pass


# =============================================================================
# LOAD / SAVE
# =============================================================================
def load_registry(path: str = REGISTRY_FILE) -> dict:
    try:
        with open(path) as f:
            reg = json.load(f)
    except FileNotFoundError:
        raise RegistryError(f"no registry at {path} (run `strata_manager.py init`)")
    except (OSError, json.JSONDecodeError) as e:
        raise RegistryError(f"{path}: {e}")
    validate(reg)
    return reg


def save_registry(reg: dict, path: str = REGISTRY_FILE) -> None:
    validate(reg)
    write_json(path, reg)


def write_json(path: str, doc, mode: int | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def read_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return copy.deepcopy(default)


def router_settings(reg: dict) -> dict:
    return {**ROUTER_DEFAULTS, **(reg.get("router") or {})}


def validate(reg: dict) -> None:
    if not isinstance(reg, dict):
        raise RegistryError("the registry is not a JSON object")
    engines, models = reg.get("engines") or {}, reg.get("models") or {}
    rs = router_settings(reg)
    if not isinstance(rs["allowed_hosts"], list):
        raise RegistryError('router.allowed_hosts must be a list of names, e.g. ["aibox.lan"]')
    _check_parallel(rs["parallel"], "router.parallel")
    ports: dict[int, str] = {int(rs["port"]): "the router"}
    for key, e in engines.items():
        for need in ("python", "server", "engine_arg"):
            if not e.get(need):
                raise RegistryError(f"engine {key!r}: {need!r} is missing")
        if not isinstance(e.get("default_args", {}), dict):
            raise RegistryError(f'engine {key!r}: default_args must be an object like {{"--flag": "value"}}')
        if e.get("api", "strata") not in API_KINDS:
            raise RegistryError(f"engine {key!r}: api must be one of {', '.join(API_KINDS)}")
    for key, m in models.items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", key):
            raise RegistryError(f"model key {key!r}: use lower-case letters, digits, . _ -")
        if m.get("engine") not in engines:
            raise RegistryError(f"model {key!r}: unknown engine {m.get('engine')!r}")
        for pk in ("port", "backend_port"):
            p = m.get(pk)
            if not isinstance(p, int) or not 1024 <= p <= 65535:
                raise RegistryError(f"model {key!r}: {pk} must be a port number")
            if p in ports:
                raise RegistryError(f"model {key!r}: {pk} {p} is already used by {ports[p]}")
            ports[p] = f"{key}.{pk}"
        profs = m.get("profiles") or {}
        if not profs:
            raise RegistryError(f"model {key!r}: no profiles")
        if m.get("default_profile") not in profs:
            raise RegistryError(f"model {key!r}: default_profile {m.get('default_profile')!r} is not a profile")
        if "parallel" in m:
            _check_parallel(m["parallel"], f"model {key!r}: parallel")
        for pn in profs:
            profile_chain(m, pn)          # raises on a loop or a dangling extends
            if "parallel" in profs[pn]:
                _check_parallel(profs[pn]["parallel"], f"{key}/{pn}: parallel")


def _check_parallel(v, what: str) -> None:
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= PARALLEL_MAX:
        raise RegistryError(f"{what} must be a whole number 1..{PARALLEL_MAX} (requests at once), not {v!r}")


# =============================================================================
# NAMES
# =============================================================================
def model_names(key: str, m: dict) -> list[str]:
    """Every name a request may use for this model, the primary one first."""
    names = [m.get("model_id") or key, key, *(m.get("aliases") or [])]
    out = []
    for n in names:
        if n and n.lower() not in (x.lower() for x in out):
            out.append(n)
    return out


def find_model(reg: dict, name: str) -> str | None:
    """The model key a request's "model" means, or None.

    Case-insensitive; an Ollama-style ":tag" and a "provider/" prefix are
    tried off as well, so "strata/deepseek-v4.1-flash:latest" still lands."""
    if not name:
        return None
    want = name.strip().lower()
    tries = [want]
    if ":" in want:
        tries.append(want.split(":", 1)[0])
    if "/" in want:
        tries += [t.rsplit("/", 1)[-1] for t in list(tries)]
    for t in tries:
        for key, m in (reg.get("models") or {}).items():
            if t in (n.lower() for n in model_names(key, m)):
                return key
    return None


# =============================================================================
# PROFILES
# =============================================================================
def profile_chain(m: dict, name: str) -> list[dict]:
    """The profile and everything it extends, base first."""
    profs = m.get("profiles") or {}
    chain, seen = [], []
    cur = name
    while cur:
        if cur in seen:
            raise RegistryError(f"profile loop: {' -> '.join(seen + [cur])}")
        if cur not in profs:
            raise RegistryError(f"no profile {cur!r}" + (f" (extended by {seen[-1]!r})" if seen else ""))
        seen.append(cur)
        p = profs[cur]
        chain.append(p)
        cur = p.get("extends")
    chain.reverse()
    if not chain[0].get("config"):
        raise RegistryError(f"profile {name!r}: the base of its chain has no 'config'")
    return chain


def _flag_index(args: list[str], flag: str) -> int:
    for i, a in enumerate(args):
        if a == flag or a.startswith(flag + "="):
            return i
    return -1


def set_arg(args: list[str], flag: str, value) -> list[str]:
    """Set `--flag value` in an argv list.

    value None removes the flag (and the value after it, if it has one);
    True makes it a bare switch; anything else replaces or appends the value.
    """
    args = list(args)
    i = _flag_index(args, flag)
    if i >= 0:
        has_val = "=" not in args[i] and i + 1 < len(args) and not args[i + 1].startswith("--")
        del args[i:i + (2 if has_val else 1)]
        if value is None:
            return args
        ins = [flag] if value is True else [flag, str(value)]
        args[i:i] = ins
        return args
    if value is None:
        return args
    return args + ([flag] if value is True else [flag, str(value)])


def get_arg(args: list[str], flag: str):
    i = _flag_index(args, flag)
    if i < 0:
        return None
    if "=" in args[i]:
        return args[i].split("=", 1)[1]
    if i + 1 < len(args) and not args[i + 1].startswith("--"):
        return args[i + 1]
    return True


def effective_profile(m: dict, name: str) -> dict:
    """The profile with its chain folded in: config, set_args, env, server_args."""
    out = {"config": "", "set_args": {}, "env": {}, "server_args": [], "desc": "", "idle_unload_s": None,
           "parallel": None}
    for p in profile_chain(m, name):
        if p.get("config"):
            out["config"] = p["config"]
        out["set_args"].update(p.get("set_args") or {})
        out["env"].update(p.get("env") or {})
        out["server_args"] += list(p.get("server_args") or [])
        if p.get("desc"):
            out["desc"] = p["desc"]
        if p.get("idle_unload_s") is not None:
            out["idle_unload_s"] = p["idle_unload_s"]
        if p.get("parallel") is not None:
            out["parallel"] = p["parallel"]
    return out


def parallel_for(reg: dict, key: str, profile: str) -> int:
    """How many requests the model's engine runs at once under this profile: the profile's, else the
    model's, else router.parallel (default 4)."""
    m = reg["models"][key]
    for v in (effective_profile(m, profile)["parallel"], m.get("parallel"), router_settings(reg)["parallel"]):
        if isinstance(v, int) and not isinstance(v, bool):
            return max(1, min(PARALLEL_MAX, v))
    return 1


def parallel_source(reg: dict, key: str, profile: str) -> str:
    """Where parallel_for's number comes from: 'profile', 'model' or 'default'."""
    m = reg["models"][key]
    if effective_profile(m, profile)["parallel"] is not None:
        return "profile"
    return "model" if m.get("parallel") is not None else "default"


def host_names(extra=()) -> list[str]:
    """The names clients reach this box by (IPs always pass the frontends' check).

    The hostname and localhost, the registry's router.allowed_hosts (`extra`),
    and STRATA_MGR_ALLOWED_HOSTS."""
    names = {"localhost"}
    names.update(str(x).strip().lower() for x in extra if str(x).strip())
    for n in (socket.gethostname(), socket.getfqdn()):
        if n:
            names.add(n)
            names.add(n.lower())
            names.add(n.split(".")[0].lower())
    extra = _env("STRATA_MGR_ALLOWED_HOSTS", "")
    names.update(x.strip() for x in extra.split(",") if x.strip())
    return sorted(names)


def engine_log_path(key: str) -> str:
    return os.path.join(LOG_DIR, f"{key}-engine.log")


def frontend_log_path(key: str) -> str:
    return os.path.join(LOG_DIR, f"{key}.log")


def run_config_path(key: str) -> str:
    return os.path.join(RUN_DIR, f"{key}.json")


class ApiKeyError(RegistryError):
    pass


def new_api_key() -> str:
    return "sk-strata-" + secrets.token_urlsafe(24)


def key_id(key: str) -> str:
    """A short stable id for a key that does not reveal it (status, usage, logs)."""
    return hashlib.sha256(key.encode()).hexdigest()[:10]


def mask_key(key: str) -> str:
    return key if len(key) < 20 else f"{key[:14]}…{key[-4:]}"


def _write_private(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def load_api_keys() -> list[dict]:
    """The clients' keys: [{"name", "key", "created"}]. Reads the first format (api.key) if that is all there is."""
    doc = read_json(API_KEYS_FILE, None)
    if isinstance(doc, dict):
        return [k for k in doc.get("keys") or [] if isinstance(k, dict) and k.get("key")]
    try:
        with open(LEGACY_API_KEY_FILE) as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
        made = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.stat(LEGACY_API_KEY_FILE).st_mtime))
    except OSError:
        return []
    return [{"name": "default" if i == 0 else f"key{i + 1}", "key": k, "created": made}
            for i, k in enumerate(lines)]


def save_api_keys(keys: list[dict]) -> None:
    names = [k["name"].lower() for k in keys]
    if len(set(names)) != len(names):
        raise ApiKeyError("two keys have the same name")
    _write_private(API_KEYS_FILE, json.dumps({
        "_note": "Strata router client API keys. Clients send one as 'Authorization: Bearer <key>' or "
                 "'x-api-key: <key>'. The router re-reads this file on change: no restart needed.",
        "keys": keys}, indent=1) + "\n")
    try:
        os.unlink(LEGACY_API_KEY_FILE)
    except OSError:
        pass


def ensure_api_keys() -> list[dict]:
    keys = load_api_keys()
    if not keys:
        keys = [{"name": "default", "key": new_api_key(), "created": time.strftime("%Y-%m-%d %H:%M")}]
    if not os.path.exists(API_KEYS_FILE):
        save_api_keys(keys)
    return keys


def find_api_key(keys: list[dict], ref: str) -> dict | None:
    """A key by name (any case), id, or the key itself."""
    ref = ref.strip()
    for k in keys:
        if ref.lower() == k["name"].lower() or ref == key_id(k["key"]) or ref == k["key"]:
            return k
    return None


def valid_key_name(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._@-]{0,39}", name or ""))


def backend_key(create: bool = True) -> str:
    """The key the router gives the frontends and sends them: clients never see it."""
    try:
        with open(BACKEND_KEY_FILE) as f:
            k = f.read().strip()
        if k:
            return k
    except OSError:
        pass
    if not create:
        return ""
    k = "sk-strata-backend-" + secrets.token_urlsafe(24)
    _write_private(BACKEND_KEY_FILE, k + "\n")
    return k


def build_run_config(key: str, m: dict, profile: str, extra_hosts=(), api_key: str = "",
                     reg: dict | None = None) -> dict:
    """The engine run config for a model under a profile (not written). With the registry, it also
    carries the requests-at-once setting (parallel_for) the way the model's engine takes it."""
    eff = effective_profile(m, profile)
    base_path = resolve(eff["config"])
    try:
        with open(base_path) as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise RegistryError(f"{key}/{profile}: base config {base_path}: {e}")
    args = list(cfg.get("args") or [])
    if reg is not None:
        for flag, val in (reg["engines"][m["engine"]].get("default_args") or {}).items():
            if get_arg(args, flag) is None:
                args = set_arg(args, flag, val)
    for flag, val in eff["set_args"].items():
        args = set_arg(args, flag, val)
    cfg["args"] = args
    if reg is not None:
        apply_parallel(cfg, reg["engines"][m["engine"]], parallel_for(reg, key, profile))
    env = dict(cfg.get("env") or {})
    for k, v in eff["env"].items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    if env:
        cfg["env"] = env
    else:
        cfg.pop("env", None)
    # The frontend's own listen settings come from the router's command line.
    for k in ("port", "host", "idle_unload_s"):
        cfg.pop(k, None)
    cfg["log"] = engine_log_path(key)
    if m.get("gpus"):
        cfg["gpu"] = list(m["gpus"])
    hosts = list(cfg.get("allowed_hosts") or [])
    for n in host_names(extra_hosts):
        if n not in hosts:
            hosts.append(n)
    cfg["allowed_hosts"] = hosts
    # The frontend answers to the registry's names too: Strata rejects a request naming another Strata catalog
    # model ("qwen3.8-flash-next-128k" against a config named "qwen3.8-flash-next"), and echoes an alias back.
    aliases = list(cfg.get("aliases") or [])
    for n in model_names(key, m):
        if n != cfg.get("model_name") and n not in aliases:
            aliases.append(n)
    cfg["aliases"] = aliases
    if api_key:
        # The router's backend key: the frontend checks it (the router swaps a client's key for it), and a
        # frontend with a key skips its Host check.
        cfg["api_key"] = api_key
    else:
        cfg.pop("api_key", None)
    cfg["_strata_manager"] = {"model": key, "profile": profile, "base": base_path,
                              "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    return cfg


def apply_parallel(cfg: dict, engine: dict, n: int) -> None:
    """Requests at once, the engine family's way: the Strata servers read the run config's "parallel" (and
    pass the engine --batch / --parallel themselves); Maya's server takes the engine's own --parallel N."""
    flag = engine.get("parallel_arg")
    if flag:
        cfg["args"] = set_arg(cfg.get("args") or [], flag, n if n > 1 else None)
        cfg.pop("parallel", None)
    elif n > 1:
        cfg["parallel"] = n
    else:
        cfg.pop("parallel", None)


def frontend_argv(reg: dict, key: str, profile: str, run_cfg_path: str) -> list[str]:
    m = reg["models"][key]
    e = reg["engines"][m["engine"]]
    rs = router_settings(reg)
    eff = effective_profile(m, profile)
    server = e["server"] if isinstance(e["server"], list) else [e["server"]]
    argv = [e["python"], *server, "--engine", e["engine_arg"], "--config", run_cfg_path,
            "--port", str(m["backend_port"]), "--host", rs["backend_host"]]
    if e.get("api", "strata") == "strata":
        argv.append("--lazy")           # the router decides when the GPUs are this model's
    argv += list(e.get("extra_args") or [])
    argv += list(m.get("server_args") or [])
    argv += eff["server_args"]
    return argv


def frontend_env(reg: dict, key: str) -> dict[str, str]:
    m = reg["models"][key]
    e = reg["engines"][m["engine"]]
    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": RUN_HOME,
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_HOME": "/opt/cuda",
        "CUDA_PATH": "/opt/cuda",
    }
    env.update({k: str(v) for k, v in (e.get("env") or {}).items()})
    env.update({k: str(v) for k, v in (m.get("env") or {}).items()})
    return env


def idle_unload_for(reg: dict, key: str, profile: str) -> float:
    m = reg["models"][key]
    eff = effective_profile(m, profile)
    for v in (eff["idle_unload_s"], m.get("idle_unload_s")):
        if v is not None:
            return float(v)
    return float(router_settings(reg)["idle_unload_s"])


# =============================================================================
# GROUPS (written by the manager, read by the router at boot)
# =============================================================================
def load_groups() -> dict:
    doc = read_json(GROUPS_FILE, {}) or {}
    if not isinstance(doc.get("slots"), dict):
        doc["slots"] = {}
    b = doc.get("boot")
    doc["boot"] = b if isinstance(b, int) and 1 <= b <= GROUP_SLOTS else 0
    return doc


def save_groups(doc: dict) -> None:
    out = {"slots": doc.get("slots") or {}}
    if doc.get("boot"):
        out["boot"] = doc["boot"]
    write_json(GROUPS_FILE, out)


# =============================================================================
# THE DEFAULT REGISTRY (what `init` writes): the three servers of 2026-11-24
# =============================================================================
DSV41_SRC = "/mnt/stor1/strata/src-dsv41"
FLASHNEXT_TERMINAL = "/mnt/stor1/flashnext-lab/engines/strata-v0220/terminal"
MAYA_ROOT = "/mnt/stor1/glm53-lab/engines/maya-1181"  # v1.1.81 since 2026-11-25 (was dsv41-lab/engines/project-maya, v1.1.76)

# base config source -> file under configs/ (copied once by `init`)
DEFAULT_CONFIG_SOURCES = {
    "deepseek/ud-q8.json": "/mnt/stor1/strata/configs/dsv41-ud-q8.json",
    "glm/maya-m.json": "/mnt/stor1/glm53-lab/configs/maya-m.json",
    "glm/maya-l.json": "/mnt/stor1/glm53-lab/configs/maya-l.json",
    "flashnext/ud-q4_k_xl.json": "/mnt/stor1/flashnext-lab/configs/flashnext-best.json",
}


def default_registry() -> dict:
    return {
        "router": {"port": 10100, "host": "0.0.0.0", "default_model": "deepseek",
                   "allowed_hosts": ["aibox.example.lan"], "parallel": 4},
        "engines": {
            "strata-dsv41": {
                "desc": "strata-dsv41 0.1.59.1 (tag v0.2.13.1, sm_70 build) behind its own serve.server",
                "python": "/mnt/stor1/strata/venv/bin/python",
                "server": ["-m", "serve.server"],
                "cwd": DSV41_SRC,
                "engine_arg": "strata",
                "api": "strata",
                "extra_args": ["--offline"],
            },
            "strata-0220": {
                "desc": "Strata v0.2.20 prebuilt CUDA 12 engine (0.1.66) + its terminal server",
                "python": f"{FLASHNEXT_TERMINAL}/.venv/bin/python",
                "server": [f"{FLASHNEXT_TERMINAL}/serve/server.py"],
                "cwd": FLASHNEXT_TERMINAL,
                "engine_arg": "strata",
                "api": "strata",
                "default_args": {"--kv-resident": "32768"},   # KV streaming: slots take ~1 GiB, not 3.65 (256K)
            },
            "maya": {
                "desc": "Project Maya (maya binary, built 2026-11-24) + its serve/server.py",
                "python": "/mnt/stor1/strata/venv/bin/python",
                "server": ["serve/server.py"],
                "cwd": MAYA_ROOT,
                "engine_arg": "maya",
                "api": "maya",
                "parallel_arg": "--parallel",   # Maya's server passes the engine's own flag through
                "default_args": {"--kv-streaming": "on"},
            },
        },
        "models": {
            "deepseek": {
                "name": "DeepSeek-V4.1-Flash",
                "model_id": "deepseek-v4.1-flash",
                "aliases": ["dsv41", "deepseek-v4.1", "deepseek-v4-flash", "ds"],
                "engine": "strata-dsv41",
                "port": 10105,
                "backend_port": 10151,
                "gpus": [0, 1],
                "default_profile": "prod",
                "profiles": {
                    "prod": {
                        "desc": "UD-Q8_K_XL, DSpark on, tp 1, 5 experts, 16K prefill chunks, 128K ctx "
                                "(production 2026-11-23: ~35-41 tok/s code, ~314 tok/s prefill @31K)",
                        "config": "configs/deepseek/ud-q8.json",
                    },
                    "full": {
                        "desc": "prod with all 6 routed experts (full quality, a little slower)",
                        "extends": "prod",
                        "set_args": {"--experts": "6"},
                    },
                    "prod-1m": {
                        "desc": "prod with the full native 1M context (1,048,576; YaRN 64K x16)",
                        "extends": "prod",
                        "set_args": {"--max-context": "1048576"},
                    },
                },
            },
            "glm": {
                "name": "GLM-5.3-Flash",
                "model_id": "glm-5.3-flash",
                "aliases": ["glm-5.3", "glm53", "glm-5.3-flash-maya", "maya"],
                "engine": "maya",
                "port": 10120,
                "backend_port": 10152,
                "gpus": [0, 1],
                "default_profile": "maya-m",
                "profiles": {
                    "maya-m": {
                        "desc": "Maya-M (108 GiB) + MAYA_GLM_PCIE_SHARE=0.10, 64K ctx "
                                "(best lossless: 33-37 cold / 42-44 warm tok/s, 446-559 prefill)",
                        "config": "configs/glm/maya-m.json",
                    },
                    "maya-l": {
                        "desc": "Maya-L (146 GiB) + PCIE_SHARE=0, higher quality (26 cold / 33 warm tok/s)",
                        "config": "configs/glm/maya-l.json",
                    },
                    "maya-m-fast": {
                        "desc": "maya-m + MAYA_GLM_ROUTE_AFFINITY=0.2: 48-52 tok/s but LOSSY (answers change)",
                        "extends": "maya-m",
                        "env": {"MAYA_GLM_ROUTE_AFFINITY": "0.2"},
                    },
                    "maya-m-1m": {
                        "desc": "maya-m with the full native 1M context (1,048,576; KV streamed from host RAM "
                                "past the resident cells)",
                        "extends": "maya-m",
                        "set_args": {"--max-context": "1048576"},
                    },
                },
            },
            "flashnext": {
                "name": "Qwen3.8-Flash-Next",
                "model_id": "qwen3.8-flash-next",
                "aliases": ["flashnext", "flash-next", "qwen3.8", "qwen3.8-flash"],
                "engine": "strata-0220",
                "port": 10130,
                "backend_port": 10153,
                "gpus": [0, 1],
                "default_profile": "best",
                "profiles": {
                    "best": {
                        "desc": "UD-Q4_K_XL + DFlash2 (spec 6, conf 0.45), GPU1 as NVLink peer expert tier, "
                                "kv int8, 64K ctx (~95-145 tok/s, ~1.6-1.9K prefill)",
                        "config": "configs/flashnext/ud-q4_k_xl.json",
                        # 2 requests at once: the batch slots are carved after the expert cache is sized, which
                        # left 339 MiB free with the engine's 700 MiB reserve (<512 MiB: driver paging risk).
                        "set_args": {"--vram-reserve-mib": "1536"},
                    },
                },
            },
            # The same tuned setup with a longer context window (the model's native context is 256K). Separate
            # models rather than profiles so a client picks the window by name; they share the GPUs as usual.
            **{f"flashnext-{k}k": {
                "name": f"Qwen3.8-Flash-Next {k}K",
                "model_id": f"qwen3.8-flash-next-{k}k",
                "aliases": [f"flashnext-{k}k", f"flash-next-{k}k", f"qwen3.8-{k}k"],
                "engine": "strata-0220",
                "port": port,
                "backend_port": bport,
                "gpus": [0, 1],
                "default_profile": "best",
                "profiles": {
                    "best": {
                        "desc": f"Flash-Next best with a {k}K context (the KV cache takes VRAM from the expert cache)",
                        "config": "configs/flashnext/ud-q4_k_xl.json",
                        # The batch slots of 2 requests at once are carved after the expert cache is sized,
                        # so keep VRAM back (<512 MiB free risks driver paging): with the engine's 700 MiB
                        # 128K had 423 MiB free; 256K, at 768, had 37 MiB (~3 GB of slot state at 256K).
                        "set_args": {"--max-context": str(k * 1024),
                                     "--vram-reserve-mib": "2048" if k == 256 else "1536"},
                    },
                },
            } for k, port, bport in ((128, 10132, 10154), (256, 10133, 10155))},
        },
    }
