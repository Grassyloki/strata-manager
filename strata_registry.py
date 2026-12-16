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
import tempfile
import time

VERSION = "1.3.0"          # strata_manager.py and strata_router.py report this; tag releases v<VERSION>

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
STRATA_ROOT = _env("STRATA_MGR_ROOT", "/srv/strata")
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
HISTORY_KEEP = 100                 # registry versions kept in MGR_DIR/history (save_registry)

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
    "max_body_mib": 256,          # the largest request body the router accepts (base64 images, long prompts)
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
    """Validate and write the registry; the version it replaces goes to HISTORY_DIR (see keep_history)."""
    validate(reg)
    text = json.dumps(reg, indent=1) + "\n"
    keep_history(path, text)
    _atomic_write(path, text, 0o644)


def keep_history(path: str, new_text: str = "", old: str | None = None) -> str:
    """Copy the file at `path` (or `old`, its text before an edit made elsewhere) into the history folder beside it
    as it is replaced by `new_text` (nothing when missing or unchanged), keeping the newest HISTORY_KEEP copies.
    Returns the copy's path, or ""."""
    if old is None:
        try:
            with open(path) as f:
                old = f.read()
        except OSError:
            return ""
    if old == new_text:
        return ""
    stem = os.path.splitext(os.path.basename(path))[0]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    n = max((k[1] + 1 for k, _ in _history_entries(path) if k[0] == stamp), default=0)
    dst = os.path.join(os.path.dirname(path), "history", f"{stem}-{stamp}" + (f"-{n}" if n else "") + ".json")
    _atomic_write(dst, old, 0o644)
    for _, old_copy in _history_entries(path)[HISTORY_KEEP:]:
        try:
            os.remove(old_copy)
        except OSError:
            pass
    return dst


def _history_entries(path: str) -> list[tuple[tuple[str, int], str]]:
    """((time stamp, number within that second), copy) of `path`'s kept copies, newest first."""
    hist = os.path.join(os.path.dirname(path), "history")
    stem = os.path.splitext(os.path.basename(path))[0]
    try:
        names = os.listdir(hist)
    except OSError:
        return []
    found = []
    for n in names:
        m = re.fullmatch(rf"{re.escape(stem)}-(\d{{8}}-\d{{6}})(?:-(\d+))?\.json", n)
        if m:
            found.append(((m[1], int(m[2] or 0)), os.path.join(hist, n)))
    return sorted(found, reverse=True)


def history(path: str = REGISTRY_FILE) -> list[str]:
    """The kept copies of `path`, newest first."""
    return [p for _, p in _history_entries(path)]


def _atomic_write(path: str, text: str, mode: int) -> None:
    """Write via a fresh temp file (O_EXCL, random name) and rename it over `path`. The manager runs as root
    in folders the service account owns: a predictable temp name there could be a planted symlink."""
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=f".{os.path.basename(path)}.", suffix=".tmp")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_json(path: str, doc, mode: int | None = None) -> None:
    _atomic_write(path, json.dumps(doc, indent=1) + "\n", 0o644 if mode is None else mode)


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
        raise RegistryError('router.allowed_hosts must be a list of names, e.g. ["gpu.example.lan"]')
    _check_parallel(rs["parallel"], "router.parallel")
    mb = rs["max_body_mib"]
    if isinstance(mb, bool) or not isinstance(mb, (int, float)) or not 1 <= mb <= 65536:
        raise RegistryError(f"router.max_body_mib must be a number of MiB, 1..65536, not {mb!r}")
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
        for pn, p in profs.items():
            profile_chain(m, pn)          # raises on a loop or a dangling extends
            if "parallel" in p:
                _check_parallel(p["parallel"], f"{key}/{pn}: parallel")
            if "port" in p:
                pp = p["port"]
                if isinstance(pp, bool) or not isinstance(pp, int) or not 1024 <= pp <= 65535:
                    raise RegistryError(f"{key}/{pn}: port must be a port number")
                if pp in ports:
                    raise RegistryError(f"{key}/{pn}: port {pp} is already used by {ports[pp]}")
                ports[pp] = f"{key}/{pn}"
            if not isinstance(p.get("names", []), list) or not all(isinstance(n, str) and n.strip()
                                                                   for n in p.get("names", [])):
                raise RegistryError(f'{key}/{pn}: names must be a list like ["model-256k"]')
            if not isinstance(p.get("quant", ""), str):
                raise RegistryError(f'{key}/{pn}: quant must be text, e.g. "UD-Q4_K_XL"')
            if not isinstance(p.get("weights", ""), str):
                raise RegistryError(f'{key}/{pn}: weights must be text, e.g. "deepseek-v4.1f-1214"')
    # A profile's names pick that profile: each may mean only one thing.
    taken = {n.lower(): key for key, m in models.items() for n in model_names(key, m)}
    for key, m in models.items():
        for pn, p in (m.get("profiles") or {}).items():
            for n in p.get("names", []):
                other = taken.get(n.lower())
                if other is not None:
                    raise RegistryError(f"{key}/{pn}: the name {n!r} is already {other}'s")
                taken[n.lower()] = f"{key}/{pn}"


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


def profile_names(m: dict, profile: str) -> list[str]:
    """The names that pick this profile of the model (its own "names"; not inherited through extends)."""
    return list(((m.get("profiles") or {}).get(profile) or {}).get("names") or [])


def request_name(key: str, m: dict, profile: str | None = None) -> str:
    """The name to send for the model, or for one of its profiles when that profile has names of its own."""
    names = profile_names(m, profile) if profile else []
    return names[0] if names else model_names(key, m)[0]


def find_target(reg: dict, name: str) -> tuple[str, str | None] | None:
    """(model key, profile) a request's "model" means, or None. The profile is None for the model's own names
    (whatever profile it is set to) and the profile for one of a profile's "names".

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
                return key, None
            for pn in m.get("profiles") or {}:
                if t in (n.lower() for n in profile_names(m, pn)):
                    return key, pn
    return None


def find_model(reg: dict, name: str) -> str | None:
    """The model key a request's "model" means (a profile's name means its model), or None."""
    hit = find_target(reg, name)
    return hit[0] if hit else None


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
           "parallel": None, "quant": "", "weights": ""}
    for p in profile_chain(m, name):
        if p.get("config"):
            out["config"] = p["config"]
            out["quant"] = out["weights"] = ""     # another base config: what it inherited may not hold
        for k in ("quant", "weights"):
            if p.get(k):
                out[k] = p[k]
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


# A quant in a model file's or pack's name: UD-Q4_K_XL, Q8_0, IQ3_XXS (also written iq3xxs), BF16, MXFP4 ...
_QUANT_RE = re.compile(r"(?<![a-z0-9])(ud[-_])?(i?q[1-8])((?:_?(?:xxs|xs|nl|xl|k|s|m|l|0|1))*)(?![a-z0-9])"
                       r"|(?<![a-z0-9])(bf16|f16|f32|mxfp4|mxfp8|nvfp4|fp8)(?![a-z0-9])", re.I)
_QUANT_PART = re.compile(r"_?(xxs|xs|nl|xl|k|s|m|l|0|1)", re.I)
MODEL_FILE_ARGS = ("--native", "--model", "-m", "--gguf", "--pack", "--glm-pack")   # first one that names a quant


def quant_of(path: str) -> str:
    """The quant a model file's or pack folder's name says, e.g. "UD-Q8_K_XL" for .../dsv41-ud-q8_k_xl ("": none)."""
    m = _QUANT_RE.search(os.path.basename(path.rstrip("/")))
    if not m:
        return ""
    if m.group(4):
        return m.group(4).upper()
    parts = [p.upper() for p in _QUANT_PART.findall(m.group(3) or "")]
    return ("UD-" if m.group(1) else "") + "_".join([m.group(2).upper()] + parts)


def profile_args(reg: dict, key: str, profile: str) -> list[str]:
    """The engine args the profile runs with (base config, engine defaults, set_args), without building the whole
    run config ([] when the profile or its base config is broken)."""
    m = reg["models"][key]
    try:
        eff = effective_profile(m, profile)
    except RegistryError:
        return []
    args = list((read_json(resolve(eff["config"]), {}) or {}).get("args") or [])
    for flag, val in ((reg["engines"].get(m["engine"]) or {}).get("default_args") or {}).items():
        if get_arg(args, flag) is None:
            args = set_arg(args, flag, val)
    for flag, val in eff["set_args"].items():
        args = set_arg(args, flag, val)
    return args


def profile_context(reg: dict, key: str, profile: str) -> int | None:
    """The profile's context window (--max-context), or None."""
    v = get_arg(profile_args(reg, key, profile), "--max-context")
    return int(v) if isinstance(v, str) and v.isdigit() else None


GGUF_FILE_ARGS = ("--native", "--model", "-m", "--gguf")


def weights_of(path: str) -> str:
    """The model a GGUF file's name says: Qwen3.8-Flash-Next for .../Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf."""
    name = os.path.basename(path)
    if not name.lower().endswith(".gguf"):
        return ""
    name = re.sub(r"-\d{5}-of-\d{5}$", "", name[:-5])
    m = _QUANT_RE.search(name)
    return name[:m.start()].rstrip("-_.") if m and m.start() > 0 else name


def profile_weights(reg: dict, key: str, profile: str) -> str:
    """The model the profile runs: its own (or inherited) "weights", else its GGUF file's name, else the base
    config's model_name (which a Strata engine may need to be a catalog name, not the real model)."""
    m = reg["models"][key]
    try:
        eff = effective_profile(m, profile)
    except RegistryError:
        return ""
    if eff["weights"]:
        return eff["weights"]
    args = profile_args(reg, key, profile)
    for flag in GGUF_FILE_ARGS:
        v = get_arg(args, flag)
        if isinstance(v, str) and weights_of(v):
            return weights_of(v)
    return str((read_json(resolve(eff["config"]), {}) or {}).get("model_name") or "")


def profile_quant(reg: dict, key: str, profile: str) -> str:
    """The profile's quant: its own (or inherited) "quant", else what its base config's model file is named."""
    try:
        q = effective_profile(reg["models"][key], profile)["quant"]
    except RegistryError:
        return ""
    if q:
        return q
    args = profile_args(reg, key, profile)
    for flag in MODEL_FILE_ARGS:
        v = get_arg(args, flag)
        if isinstance(v, str) and quant_of(v):
            return quant_of(v)
    return ""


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
    _atomic_write(path, text, 0o600)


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
    for n in model_names(key, m) + [n for pn in m.get("profiles") or {} for n in profile_names(m, pn)]:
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
# THE EXAMPLE REGISTRY (what `init` writes when given nothing else)
# =============================================================================
EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
EXAMPLE_REGISTRY = os.path.join(EXAMPLES_DIR, "models.example.json")
EXAMPLE_CONFIG_DIR = os.path.join(EXAMPLES_DIR, "configs")


def default_registry(path: str = EXAMPLE_REGISTRY) -> dict:
    """A registry to start from: the example shipped with the code (or another file). Nothing about the box
    this runs on lives in the code; the site's own registry is MGR_DIR/models.json."""
    with open(path) as f:
        reg = json.load(f)
    reg.pop("_note", None)
    validate(reg)
    return reg
