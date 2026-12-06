# Changelog

## Unreleased

- **Router: no second frontend at startup.** The router opened its ports and
  then started the lazy frontends without the model's lock, so a request that
  arrived in that moment started one of its own: the second frontend could not
  bind, exited, and the request got a 503 while the first frontend ran on with
  nobody owning it. The startup now takes the lock and skips a frontend that
  is already running.
- **Router: no "not loaded" 503 while a frontend starts.** A GET on a model's
  port (`/v1/status`, `/metrics`...) that came in after the ports opened but
  before the router had started that model's frontend got the 503 "not
  loaded" page. The startup now locks the frontends before it opens the ports.
  A request that finds a lazy frontend down waits for a start or restart in
  progress (up to 30 s) before it answers (CI run 47247459826,
  `test_10_keys_live_and_swapped`).
- Engines: an engine whose models were promoted to its staged successor shows
  as `replaced` (the rollback target), no longer as `staged` with a promote hint.
- TUI: staging an engine asks first (a stray Enter on the Engines screen used
  to start a download and build).
- Example registry: Project Maya's configure step names `-DMAYA_ENABLE_CUDA=ON`
  (without it the fresh build has no `maya` target); README says why build
  steps must repeat the running build's options.
- Tests: the router test ports are chosen together; one sandbox a process whichever way the tests are run; the
  router's own output is kept and shown on CI.

## 1.2.0 (2026-12-03)

- **Engine versions and updates** (`engines`, TUI "Engines: versions and
  updates"): each engine's checkout tag vs its GitHub upstream's latest
  release, flagged in `status` and the TUI header. `engines stage` builds a
  new version beside the running one (git worktree at the tag, local patches
  carried over, sha256-checked release files, builds as the service account,
  a new venv only when requirements change) as a new engine entry;
  `engines promote` moves models to it (path-checked copies of their base
  configs, registry backup, router reload, `--restart`); `engines rollback`
  undoes it.
- Engines opt in with a `source` block (see README); a `hold` keeps one
  pinned but listed.

## 1.1.0 (2026-12-03)

First public release.

- **Security:** the router checks the API key on the headers before it reads
  a request body, and refuses bodies over `router.max_body_mib` (256 MiB) with
  413. Before, a client without a key could make it buffer an unbounded body.
- **Security:** the router's status page shows other machines without a key
  no model list.
- **Security:** root writes into the service account's folder through
  `O_EXCL` random temp files (no planted-symlink overwrite), and chowns with
  fd-relative `fwalk` (no symlink race).
- **Security:** `router install` and `update` refuse a checkout that anyone
  but root can write; the installed copy is written atomically, root-owned,
  with a `VERSION` stamp. The unit gets systemd hardening that leaves CUDA
  alone.
- New `update` command: fast-forward only, shows incoming commits, runs the
  tests and checks the site registry before keeping the new code, optional
  signature check (`--verify`), `--install` restarts the router on it.
- No host-specific defaults in the code: `init` starts from
  `examples/models.example.json` (or `--from FILE`); the default root is
  `/srv/strata`; the paths are written into the unit so the installed router
  matches the CLI.
- `--version`; `router status` shows the installed and checkout versions.
- `doctor`: lab scripts to check come from `STRATA_MGR_LAB_SCRIPTS`; checks
  the checkout's ownership.
- GitHub Actions runs the tests on Python 3.11-3.13.

## 1.0

The router rewrite: DeepSeek / GLM / Flash-Next behind one GPU owner, API
keys, requests at once, KV streaming defaults, 1M-context profiles.
