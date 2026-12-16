"""
strata_engines.py -- engine versions and updates, for strata_manager.py (root).

What each registry engine runs, what its GitHub upstream has released, and a
staged, reversible update:

  check     the engine's checkout tag vs the upstream's latest release (cached)
  stage     a new checkout beside the old one at the new tag (a git worktree),
            the release's prebuilt files (sha256-checked against the release's
            SHA256SUMS), the old checkout's local patches re-applied, the build
            steps run as the service account, a new venv only if the
            requirements changed. It becomes a NEW engine entry; no model uses
            it yet, so nothing that serves changes.
  promote   point models at the new engine: their base configs are copied with
            the old folders swapped for the new ones (every path checked), and
            what they ran before is kept in the model for rollback.
  rollback  put those models back on what they ran before.

An engine opts in with a "source" block in the registry:

  "source": {
    "repo": "Niko1221/Strata",          GitHub owner/name
    "checkout": "/srv/.../strata-v0222", the git checkout it runs from (default: the git top of its cwd)
    "dir": "strata-v{nodots}",           a version's checkout folder, beside the old one
                                         ({tag} v0.2.22, {ver} 0.2.22, {nodots} 0222)
    "assets": [{"pattern": "strata-engine-*-linux-x86_64-cuda-cuda12.tar.gz",
                "dir": "strata-{nodots}-bin"}],   release files, unpacked into a folder beside the checkout
    "build": [["cmake", "-S", ".", "-B", "build"], ["cmake", "--build", "build"]],
                                         argv lists run in the new checkout as the service account (nice'd, so serving goes on)
    "carry_patches": true,               re-apply the old checkout's uncommitted changes (default true)
    "venv": "terminal/requirements.txt", a new venv when this file changed between versions
    "hold": "why"                        report updates, but stage only with --force
  }

Standard library only.
"""
from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
import os
import pwd
import re
import shutil
import subprocess
import tarfile
import time
import urllib.error
import urllib.request

import strata_registry as sr

CACHE_FILE = os.path.join(sr.MGR_DIR, "engine_versions.json")
CACHE_TTL_S = 6 * 3600
API = "https://api.github.com"
PREV_KEY = "_previous"          # in a promoted model: {"engine", "configs": {profile: config}, "promoted"}


class EngineError(Exception):
    pass


# =============================================================================
# VERSIONS
# =============================================================================
def vkey(tag: str) -> tuple:
    """A sortable key for a tag: v0.2.22 -> (0, 2, 22); v1.1.81-rc1 sorts below v1.1.81."""
    t = (tag or "").strip().lstrip("vV")
    main, _, pre = t.partition("-")
    nums = tuple(int(x) for x in re.findall(r"\d+", main))
    return nums + ((1,) if not pre else (0, pre))


def fmt_dir(pattern: str, tag: str) -> str:
    ver = tag.lstrip("vV")
    return pattern.format(tag=tag, ver=ver, nodots=ver.replace(".", ""))


def _git(cwd: str, *a: str, input_: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", cwd, *a], capture_output=True, input=input_)


def _out(r: subprocess.CompletedProcess) -> str:
    return (r.stdout or b"").decode(errors="replace").strip()


def _err(r: subprocess.CompletedProcess) -> str:
    return (r.stderr or b"").decode(errors="replace").strip()


def checkout_of(e: dict) -> str:
    src = e.get("source") or {}
    if src.get("checkout"):
        return src["checkout"]
    cwd = e.get("cwd") or ""
    r = _git(cwd, "rev-parse", "--show-toplevel") if cwd and os.path.isdir(cwd) else None
    return _out(r) if r is not None and r.returncode == 0 else ""


def running(e: dict) -> dict:
    """{"checkout", "tag" (exact, or ""), "describe", "dirty", "asset_versions"} for an engine with a source."""
    co = checkout_of(e)
    out = {"checkout": co, "tag": "", "describe": "", "dirty": False, "assets": {}}
    if not co or not os.path.isdir(co):
        return out
    r = _git(co, "describe", "--tags", "--exact-match", "HEAD")
    out["tag"] = _out(r) if r.returncode == 0 else ""
    r = _git(co, "describe", "--tags", "--always")
    out["describe"] = _out(r) if r.returncode == 0 else ""
    out["dirty"] = bool(_out(_git(co, "status", "--porcelain", "--untracked-files=no")))
    if out["tag"]:
        for a in (e.get("source") or {}).get("assets") or []:
            d = os.path.join(os.path.dirname(co), fmt_dir(a["dir"], out["tag"]))
            doc = sr.read_json(os.path.join(d, "engine-component.json"), {}) or {}
            out["assets"][d] = doc.get("version") or ("present" if os.path.isdir(d) else "missing")
    return out


# =============================================================================
# GITHUB
# =============================================================================
def _gh(path: str, timeout: float = 10):
    from strata_registry import VERSION
    req = urllib.request.Request(API + path, headers={"Accept": "application/vnd.github+json",
                                                      "User-Agent": f"strata-manager/{VERSION}",
                                                      "X-GitHub-Api-Version": "2022-11-28"})
    tok = os.environ.get("STRATA_MGR_GITHUB_TOKEN", "")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        hint = " (rate limit: set STRATA_MGR_GITHUB_TOKEN in local.env)" if e.code in (403, 429) else ""
        raise EngineError(f"GitHub {path}: HTTP {e.code}{hint}")
    except (OSError, ValueError) as e:
        raise EngineError(f"GitHub {path}: {e}")


def latest_release(repo: str) -> dict:
    """{"tag", "published", "url"}: the latest release, or the highest tag when the repo makes no releases."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo or ""):
        raise EngineError(f"source.repo {repo!r}: use owner/name")
    rel = _gh(f"/repos/{repo}/releases/latest")
    if rel and rel.get("tag_name"):
        return {"tag": rel["tag_name"], "published": rel.get("published_at", ""), "url": rel.get("html_url", "")}
    tags = _gh(f"/repos/{repo}/tags?per_page=100") or []
    names = [t["name"] for t in tags if re.match(r"v?\d", t.get("name", ""))]
    if not names:
        raise EngineError(f"{repo}: no releases or version tags")
    best = max(names, key=vkey)
    return {"tag": best, "published": "", "url": f"https://github.com/{repo}/releases/tag/{best}"}


def check(reg: dict, refresh: bool = False, fetch=latest_release) -> dict:
    """Upstream state per repo, from the cache unless it is older than CACHE_TTL_S (or refresh)."""
    cache = sr.read_json(CACHE_FILE, {}) or {}
    repos = {(e.get("source") or {}).get("repo") for e in reg.get("engines", {}).values()} - {None, ""}
    now, changed = time.time(), False
    for repo in sorted(repos):
        c = cache.get(repo) or {}
        if not refresh and c and now - c.get("checked", 0) < CACHE_TTL_S:
            continue
        try:
            cache[repo] = {**fetch(repo), "checked": now, "error": ""}
        except EngineError as e:
            cache[repo] = {**{k: c.get(k, "") for k in ("tag", "published", "url")}, "checked": now, "error": str(e)}
        changed = True
    if changed:
        try:
            sr.write_json(CACHE_FILE, cache)
        except OSError:
            pass
    return cache


def report(reg: dict, cache: dict | None = None) -> list[dict]:
    """One row per engine: key, used_by, running tag, latest, state (current|update|staged|replaced|held|unknown|untracked)."""
    cache = cache if cache is not None else (sr.read_json(CACHE_FILE, {}) or {})
    rows = []
    for k, e in reg.get("engines", {}).items():
        src = e.get("source") or {}
        used = [m for m, md in reg.get("models", {}).items() if md.get("engine") == k]
        row = {"engine": k, "used_by": used, "repo": src.get("repo", ""), "running": "", "latest": "",
               "state": "untracked", "note": "", "dirty": False}
        if not src.get("repo"):
            rows.append(row)
            continue
        run = running(e)
        c = cache.get(src["repo"]) or {}
        row.update(running=run["tag"] or run["describe"] or "?", latest=c.get("tag", ""), dirty=run["dirty"],
                   note=c.get("error", ""))
        if not c.get("tag") or not run["tag"]:
            row["state"] = "unknown"
            if not run["tag"]:
                row["note"] = row["note"] or f"{run['checkout'] or 'no checkout'} is not at a release tag"
        elif vkey(c["tag"]) > vkey(run["tag"]):
            row["state"] = "held" if src.get("hold") else "update"
            if src.get("hold"):
                row["note"] = src["hold"]
            staged = [sk for sk, se_ in reg["engines"].items()
                      if (se_.get("staged") or {}).get("from") == k and se_["staged"].get("tag") == c["tag"]]
            serving = [sk for sk in staged if any(m.get("engine") == sk for m in reg["models"].values())]
            if serving and not row["used_by"]:
                # promoted: the models moved on and this one is what `engines rollback` returns them to
                row["state"] = "replaced"
                row["note"] = f"its models run on {serving[0]} now; kept for `engines rollback MODEL`"
            elif staged and row["state"] == "update":
                row["state"] = "staged"
                row["note"] = f"staged as {staged[0]}: `engines promote {k} {staged[0]}`"
        else:
            row["state"] = "current"
        rows.append(row)
    return rows


def pending(reg: dict) -> list[dict]:
    """Engines that serve a model and have an update upstream (from the cache; no network)."""
    return [r for r in report(reg) if r["state"] in ("update", "staged") and r["used_by"]]


# =============================================================================
# STAGE
# =============================================================================
def _download(url: str, dst: str, sha256: str = "") -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "strata-manager", "Accept": "application/octet-stream"})
    tmp = dst + ".part"
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            h.update(b)
            f.write(b)
    if sha256 and h.hexdigest() != sha256.lower():
        os.unlink(tmp)
        raise EngineError(f"{os.path.basename(dst)}: sha256 {h.hexdigest()} is not the release's {sha256}")
    os.replace(tmp, dst)


def _sums(text: str) -> dict[str, str]:
    out = {}
    for ln in text.splitlines():
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$", ln)
        if m:
            out[os.path.basename(m.group(2))] = m.group(1).lower()
    return out


def safe_extract(archive: str, dest: str, strip: int = 0) -> list[str]:
    """Unpack regular files and folders only, each inside dest (no links, devices, absolute or .. paths)."""
    names = []
    real = os.path.realpath(dest)
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            parts = [p for p in m.name.split("/") if p not in ("", ".")][strip:]
            if not parts:
                continue
            if ".." in parts or m.name.startswith("/"):
                raise EngineError(f"{os.path.basename(archive)}: unsafe path {m.name!r}")
            if not (m.isfile() or m.isdir()):
                raise EngineError(f"{os.path.basename(archive)}: {m.name!r} is a link or special file")
            target = os.path.join(real, *parts)
            if os.path.commonpath([real, os.path.realpath(target)]) != real:
                raise EngineError(f"{os.path.basename(archive)}: {m.name!r} leaves the folder")
            if m.isdir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            src = t.extractfile(m)
            with open(target, "wb") as f:
                shutil.copyfileobj(src, f)
            os.chmod(target, 0o755 if m.mode & 0o111 else 0o644)
            names.append("/".join(parts))
    return names


def _owner(path: str, uid: int, gid: int, readonly: bool) -> None:
    for root, dirs, files, fd in os.fwalk(path, follow_symlinks=False):
        try:
            os.chown(fd, uid, gid)
            if readonly:
                os.chmod(fd, os.stat(fd).st_mode & ~0o022)
        except OSError:
            pass
        for n in dirs + files:
            try:
                os.chown(n, uid, gid, dir_fd=fd, follow_symlinks=False)
                if readonly:
                    st = os.stat(n, dir_fd=fd, follow_symlinks=False)
                    if not os.path.islink(os.path.join(root, n)):
                        os.chmod(n, st.st_mode & ~0o022, dir_fd=fd)
            except (OSError, NotImplementedError):
                pass


def _run_as(user: str, argv: list[str], cwd: str, log_path: str, env: dict | None = None) -> None:
    nice = ["nice", "-n", "10", "ionice", "-c", "3"] if shutil.which("ionice") else ["nice", "-n", "10"]
    full = ["runuser", "-u", user, "--", "env", f"HOME={sr.RUN_HOME}", *[f"{k}={v}" for k, v in (env or {}).items()],
            *nice, *argv] if os.geteuid() == 0 and user != pwd.getpwuid(os.geteuid()).pw_name else [*nice, *argv]
    with open(log_path, "a") as log:
        log.write(f"\n$ {' '.join(argv)}   (in {cwd})\n")
        log.flush()
        p = subprocess.Popen(full, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = []
        for line in p.stdout:
            log.write(line)
            tail = (tail + [line.rstrip()])[-15:]
            print(f"    {line.rstrip()[:160]}", flush=True)
        if p.wait():
            raise EngineError(f"`{' '.join(argv)}` failed ({p.returncode}); last lines:\n      "
                              + "\n      ".join(tail) + f"\n    full log: {log_path}")


def new_key(key: str, old_tag: str, new_tag: str) -> str:
    on, nn = fmt_dir("{nodots}", old_tag), fmt_dir("{nodots}", new_tag)
    return key.replace(on, nn) if on and on in key else f"{key}-{nn}"


def relocate(obj, mapping: dict[str, str]):
    """Every string that is, or starts with, an old folder (as a whole path component) gets the new one."""
    if isinstance(obj, str):
        for old, new in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
            if obj == old or obj.startswith(old.rstrip("/") + "/"):
                return new + obj[len(old.rstrip("/")):]
        return obj
    if isinstance(obj, list):
        return [relocate(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: relocate(v, mapping) for k, v in obj.items()}
    return obj


def stage(reg: dict, key: str, to: str = "", force: bool = False, log=print, fetch_release=None) -> str:
    """Stage `to` (default: the latest release) of engine `key` as a new engine entry; returns its key.
    Saves the registry. Safe to re-run: an existing checkout at the same tag is reused."""
    if key not in reg["engines"]:
        raise EngineError(f"no engine {key!r}")
    e = reg["engines"][key]
    src = e.get("source") or {}
    if not src.get("repo") or not src.get("dir"):
        raise EngineError(f"engine {key!r} has no source block with repo and dir (see strata_engines.py)")
    run = running(e)
    old_dir, cur = run["checkout"], run["tag"]
    if not cur:
        raise EngineError(f"{old_dir or key}: not at a release tag, so its folders can't be mapped to a new version")
    target = to or latest_release(src["repo"])["tag"]
    if vkey(target) <= vkey(cur) and not force:
        raise EngineError(f"{key} runs {cur}; {target} is not newer (--force to stage it anyway)")
    if src.get("hold") and not force:
        raise EngineError(f"{key} is held: {src['hold']} (--force to stage {target} anyway)")
    parent = os.path.dirname(old_dir)
    new_dir = os.path.join(parent, fmt_dir(src["dir"], target))
    if new_dir == old_dir:
        raise EngineError(f"source.dir {src['dir']!r} gives the same folder for {cur} and {target}")
    log_path = os.path.join(sr.LOG_DIR, f"engine-stage-{key}-{target}.log")
    os.makedirs(sr.LOG_DIR, exist_ok=True)
    log(f"  {key}: {cur} -> {target}   (log {log_path})")

    # 1. the checkout: a worktree of the old one at the new tag
    r = _git(old_dir, "fetch", "--tags", "--force", "origin")
    if r.returncode:
        raise EngineError(f"git fetch in {old_dir}: {_err(r)}")
    commit = _out(_git(old_dir, "rev-parse", "--verify", "--quiet", f"refs/tags/{target}^{{commit}}"))
    if not commit:
        raise EngineError(f"{src['repo']} has no tag {target}")
    if os.path.exists(new_dir):
        have = _out(_git(new_dir, "rev-parse", "HEAD"))
        if have != commit:
            raise EngineError(f"{new_dir} exists and is not {target}: move it away first")
        unmerged = _out(_git(new_dir, "diff", "--name-only", "--diff-filter=U"))
        if unmerged or "<<<<<<<" in _out(_git(new_dir, "grep", "-l", "^<<<<<<< ", "--", ".")):
            raise EngineError(f"{new_dir} still has unresolved patch conflicts ({unmerged or 'conflict markers'}): "
                              "resolve them (and `git add` the files) before staging again")
        log(f"  reusing {new_dir} (already at {target})")
    else:
        r = _git(old_dir, "worktree", "add", "--detach", new_dir, commit)
        if r.returncode:
            raise EngineError(f"git worktree add {new_dir}: {_err(r)}")
        log(f"  checked out {target} in {new_dir}")
        # 2. local patches
        if src.get("carry_patches", True) and run["dirty"]:
            diff = _git(old_dir, "diff", "--binary", "HEAD").stdout
            r = _git(new_dir, "apply", "--3way", "--whitespace=nowarn", "-", input_=diff)
            if r.returncode:
                raise EngineError(f"the local patches of {old_dir} do not apply to {target}:\n    {_err(r)}\n"
                                  f"  {new_dir} is left as it is: fix it by hand and run stage again, or remove "
                                  f"it (git -C {old_dir} worktree remove --force {new_dir})")
            log(f"  re-applied the local patches of {os.path.basename(old_dir)} ({len(diff)} bytes)")
    mapping = {old_dir: new_dir}

    # 3. release files
    assets = src.get("assets") or []
    if assets:
        rel = (fetch_release or (lambda t: _gh(f"/repos/{src['repo']}/releases/tags/{t}")))(target)
        if not rel:
            raise EngineError(f"{src['repo']} has no release {target}")
        files = {a["name"]: a["browser_download_url"] for a in rel.get("assets") or []}
        sums_name = next((n for n in files if n.upper().startswith("SHA256SUMS")), "")
        if not sums_name:
            raise EngineError(f"release {target} has no SHA256SUMS: not installing unverified files")
        for a in assets:
            name = next((n for n in sorted(files) if fnmatch.fnmatch(n, a["pattern"])), "")
            if not name:
                raise EngineError(f"release {target} has no file matching {a['pattern']!r}")
            adir = os.path.join(parent, fmt_dir(a["dir"], target))
            mapping[os.path.join(parent, fmt_dir(a["dir"], cur))] = adir
            dl = os.path.join(adir, "dl")
            os.makedirs(dl, exist_ok=True)
            sums_path = os.path.join(dl, sums_name)
            _download(files[sums_name], sums_path)
            with open(sums_path) as f:
                want = _sums(f.read()).get(name)
            if not want:
                raise EngineError(f"{sums_name} of {target} lists no {name}")
            arch = os.path.join(dl, name)
            if not (os.path.exists(arch) and _sha256(arch) == want):
                log(f"  downloading {name}")
                _download(files[name], arch, want)
            log(f"  {name}: sha256 ok")
            got = safe_extract(arch, adir, int(a.get("strip", 0)))
            log(f"  unpacked {len(got)} files into {adir}")
            _owner(adir, 0, 0, readonly=True)

    # 4. build, as the service account
    pw = pwd.getpwnam(sr.RUN_USER)
    builds = src.get("build") or []
    new_python = None
    venv_req = src.get("venv")
    if venv_req:
        o, n = os.path.join(old_dir, venv_req), os.path.join(new_dir, venv_req)
        if not os.path.exists(n):
            raise EngineError(f"{target} has no {venv_req}")
        if not os.path.exists(o) or _sha256(o) != _sha256(n):
            new_python = os.path.join(os.path.dirname(n), ".venv", "bin", "python")
    if builds or new_python:
        _owner(new_dir, pw.pw_uid, pw.pw_gid, readonly=False)
        try:
            if new_python and not os.path.exists(new_python):
                vdir = os.path.dirname(os.path.dirname(new_python))
                log(f"  {venv_req} changed: a new venv in {vdir}")
                _run_as(sr.RUN_USER, ["python3", "-m", "venv", vdir], new_dir, log_path)
                _run_as(sr.RUN_USER, [new_python, "-m", "pip", "install", "-q", "-r", os.path.join(new_dir, venv_req)],
                        new_dir, log_path)
            for argv in builds:
                if not isinstance(argv, list) or not argv:
                    raise EngineError("source.build: each step is an argv list, e.g. [\"cmake\", \"--build\", \"build\"]")
                log(f"  build: {' '.join(argv)}")
                _run_as(sr.RUN_USER, [str(x) for x in argv], new_dir, log_path)
        finally:
            _owner(new_dir, 0, 0, readonly=True)       # the service account runs it but cannot change it

    # 5. the new engine entry
    nk = new_key(key, cur, target)
    entry = relocate(copy.deepcopy(e), mapping)
    entry["python"] = new_python or e["python"]   # unchanged requirements: the old venv still serves
    entry["source"] = {**relocate(copy.deepcopy(src), mapping), "checkout": new_dir}
    entry["source"].pop("hold", None)
    entry["desc"] = f"{src['repo']} {target} (staged {time.strftime('%Y-%m-%d')} from {key})"
    entry["staged"] = {"from": key, "tag": target, "relocate": mapping, "at": int(time.time())}
    reg["engines"][nk] = entry
    sr.save_registry(reg)
    log(f"  registered engine {nk!r}; no model uses it yet.\n"
        f"  next: `engines promote {key} {nk}` moves its models (and `engines rollback MODEL` undoes that)")
    return nk


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# =============================================================================
# PROMOTE / ROLLBACK
# =============================================================================
def _abs_paths(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj] if obj.startswith("/") else []
    if isinstance(obj, list):
        return [p for x in obj for p in _abs_paths(x)]
    if isinstance(obj, dict):
        return [p for k, v in obj.items() if k != "log" for p in _abs_paths(v)]
    return []


def _versioned_name(rel: str, old_tag: str, new_tag: str) -> str:
    base, ext = os.path.splitext(rel)
    on, nn = fmt_dir("{nodots}", old_tag), fmt_dir("{nodots}", new_tag)
    if on and base.endswith("-" + on):
        return base[: -len(on)] + nn + ext
    return f"{base}-{nn}{ext}"


def promote(reg: dict, old: str, new: str, models: list[str] | None = None, force: bool = False,
            log=print) -> list[str]:
    """Move models from engine `old` to the staged engine `new`. Writes the new base configs, saves the registry
    (its previous version goes to the history). Returns the models moved."""
    ne = reg["engines"].get(new)
    if not ne or not (ne.get("staged") or {}).get("relocate"):
        raise EngineError(f"{new!r} is not a staged engine (`engines stage ENGINE` makes one)")
    if old not in reg["engines"]:
        raise EngineError(f"no engine {old!r}")
    mapping, old_tag, new_tag = ne["staged"]["relocate"], "", ne["staged"]["tag"]
    old_tag = running(reg["engines"][old])["tag"] or ""
    pick = [m for m, md in reg["models"].items() if md["engine"] == old and (not models or m in models)]
    if models:
        bad = [m for m in models if m not in pick]
        if bad:
            raise EngineError(f"not on engine {old}: {', '.join(bad)}")
    if not pick:
        raise EngineError(f"no model runs on {old}")
    plan, missing = [], []
    for m in pick:
        md = reg["models"][m]
        for pn, p in md["profiles"].items():
            if not p.get("config"):
                continue
            src_path = sr.resolve(p["config"])
            with open(src_path) as f:
                cfg = json.load(f)
            moved = relocate(cfg, mapping)
            rel = _versioned_name(p["config"], old_tag, new_tag) if moved != cfg else p["config"]
            missing += [f"{m}/{pn}: {x}" for x in _abs_paths(moved)
                        if any(x.startswith(n.rstrip("/") + "/") or x == n for n in mapping.values())
                        and not os.path.exists(x)]
            plan.append((m, pn, p["config"], rel, moved))
    for fld in ("python", "cwd"):
        x = ne.get(fld) or ""
        if x and not os.path.exists(x):
            missing.append(f"engine {new}: {fld} {x}")
    for x in ne.get("server") or []:
        full = x if os.path.isabs(x) else os.path.join(ne.get("cwd") or "", x)
        if x.endswith(".py") and not os.path.exists(full):
            missing.append(f"engine {new}: server {full}")
    if missing and not force:
        raise EngineError("the new version lacks files these configs use (build it, or --force):\n    "
                          + "\n    ".join(sorted(set(missing))))
    for m, pn, old_rel, rel, moved in plan:
        if rel != old_rel:
            dst = sr.resolve(rel)
            if not os.path.exists(dst):
                sr.write_json(dst, moved)
                log(f"  wrote   {dst}")
        md = reg["models"][m]
        prev = md.setdefault(PREV_KEY, {"engine": old, "configs": {}, "promoted": int(time.time())})
        prev["configs"].setdefault(pn, old_rel)
        md["profiles"][pn]["config"] = rel
    for m in pick:
        reg["models"][m]["engine"] = new
        log(f"  {m}: {old} -> {new}")
    sr.save_registry(reg)
    log(f"  registry saved (the previous version is in {os.path.join(sr.MGR_DIR, 'history')})")
    return pick


def rollback(reg: dict, models: list[str], log=print) -> list[str]:
    done = []
    for m in models:
        md = reg["models"].get(m)
        if md is None:
            raise EngineError(f"no model {m!r}")
        prev = md.get(PREV_KEY)
        if not prev:
            raise EngineError(f"{m} has no promotion to undo")
        if prev["engine"] not in reg["engines"]:
            raise EngineError(f"{m}: its previous engine {prev['engine']!r} is gone from the registry")
        cur = md["engine"]
        md["engine"] = prev["engine"]
        for pn, cfgp in prev["configs"].items():
            if pn in md["profiles"]:
                md["profiles"][pn]["config"] = cfgp
        del md[PREV_KEY]
        done.append(m)
        log(f"  {m}: {cur} -> {prev['engine']}")
    sr.save_registry(reg)
    return done


# =============================================================================
# REMOVE
# =============================================================================
def unused(reg: dict) -> list[str]:
    """Engines no model runs on and no promoted model would roll back to."""
    keep = {m.get("engine") for m in reg["models"].values()}
    keep |= {(m.get(PREV_KEY) or {}).get("engine") for m in reg["models"].values()}
    return [k for k in reg["engines"] if k not in keep]


def remove(reg: dict, names: list[str], log=print) -> list[str]:
    """Take engines out of the registry (their folders stay on disk: the log says which). Refuses one a model runs
    on or would roll back to. Saves the registry; returns what it removed."""
    free = set(unused(reg))
    for k in names:
        if k not in reg["engines"]:
            raise EngineError(f"no engine {k!r}")
        if k not in free:
            users = [m for m, md in reg["models"].items()
                     if k in (md.get("engine"), (md.get(PREV_KEY) or {}).get("engine"))]
            raise EngineError(f"{k} is still used by {', '.join(users)} (running, or the rollback target)")
    for k in names:
        e = reg["engines"].pop(k)
        dirs = sorted({d for d in (e.get("cwd"), (e.get("source") or {}).get("checkout")) if d})
        log(f"  removed engine {k}" + (f"; left on disk: {', '.join(dirs)}" if dirs else ""))
    if names:
        sr.save_registry(reg)
    return list(names)
