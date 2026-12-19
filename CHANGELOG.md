# Changelog

## Unreleased

Re-run `router install` (it restarts the router, which unloads the model).

- **Metrics for Telegraf / InfluxDB.** `GET /router/metrics` answers in
  InfluxDB line protocol: the router (which model is loaded), each model
  (state, profile, live tok/s, queue, all-time tokens), the frontends' engine
  counters, the loaded model's PCIe traffic, each client, and one point per
  model request (tokens, duration, wait for the GPUs, decode/prefill speed).
  `metrics` prints it; `metrics telegraf --install` writes a Telegraf config
  (`examples/telegraf-strata.conf`, with `inputs.nvidia_smi` for the GPUs)
  and reloads Telegraf. See README "Metrics".
- **Expert residency and hit rate in the metrics.** `strata_experts` in
  `/router/metrics`: the share of a loaded MoE model's experts in VRAM (all
  GPUs) and the last answer's expert cache hit rate, which the engines only
  write to their logs. The Telegraf config stays as it is.
- **Tokens per client.** The router reads the token usage of every answer it
  passes on (OpenAI, Anthropic, responses, Ollama; streamed or not) and
  counts it against the client's key, per model too, with its requests in
  flight. `apikey` and the TUI's API keys screen show tokens in/out per key;
  `/router/status` has `inflight`, `in`, `out`, `cached` per key.

## 1.3.0 (2026-12-15)

New features and a slight overhaul. Registries from 1.2 load unchanged; to
fold a variant model into its base model, move its settings into a profile
with the variant's `names` and `port` (and `backend_port` goes away with
it). Benchmark results saved by 1.3 drop `classes`, `aggregate_tps`,
`per_stream_tps` and `ttft_median` (see below). Re-run `router install`.

- **Variants as profiles.** A profile can have `names` and a `port` of its
  own: a request naming one (on the router port or the model's port), or sent
  to that port, runs that profile, so a 128K/256K/1M window or another quant
  of the same weights on the same engine is a profile of one model instead of
  a model of its own (one frontend, one backend port, one place to change).
  Switching profiles is a swap like one to another model (the running
  requests finish first; the fairness grace applies); the model's own profile
  stays, and `status` shows `256k (set: best)`. `/v1/models` lists each named
  profile with its context and quant; `load`, `test` and `benchmark` take a
  profile's name. A failed load backs off only the profile that failed.
- **Model and quant shown with the profiles.** Every profile list and picker
  (`list`, `profiles`, `settings`, the TUI's profile and benchmark pickers)
  shows the model the profile runs, its quant and context window, in
  columns; benchmark results and `/v1/models` carry both (`weights`,
  `quant`). A profile's `weights` / `quant` fields win; otherwise they are read
  from the base config's GGUF file or pack name (`dsv41-ud-q8_k_xl` ->
  `UD-Q8_K_XL`), the model falling back to the config's `model_name`.
- **Registry history.** Every change to the registry (CLI, TUI, engines,
  `profiles --edit`) keeps the version it replaced in
  `$STRATA_MGR_DIR/history/` (the newest 100). `history` lists them,
  `history diff N` shows the changes since, `history restore N` puts one back
  and reloads the router. `engines promote` no longer writes its own
  `models.json.bak-*` copies.
- **`engines remove ENGINE...` / `engines prune`** take engine entries that no
  model runs on (and none would roll back to) out of the registry; their
  folders stay on disk and are named. The TUI's Engines screen offers it.
- **`test` and `benchmark` moved to `strata_bench.py`**, and the benchmark got
  simpler: one prompt generator for the code/chat/agent context and the long
  prompts' maintenance log (the long prompt's question no longer names a
  person); a test's engine figures come from all its runs' rows at once;
  the requests-at-once results lose their duplicate fields
  (`aggregate_tps`, `per_stream_tps`, `ttft_median`: use `total_tps`,
  `decode_tps`, `ttft`) and the decode-only `classes` field is gone (it is
  `rounds.<class>.decode_tps`). Removed the unused steady-rate helper.
- **The TUI runs every action through the command line's parser**, so each
  option gets its parser default (a TUI path could miss a new option before).
- Router: the unused `socket` import is gone; `doctor` checks profile ports too.

- **Benchmark: prefill, draft and expert-cache figures.** Each run now reads
  the engine's own record of its request from the frontend's `/metrics`
  (Strata and Maya both keep one): prefill tok/s (prompt tokens read, not
  those reused from the cache), speculative drafts kept of offered, and the
  share of routed MoE experts found in VRAM. The saved JSON gets `engine`
  blocks with the counts, the engine's decode tok/s and the PCIe share. The
  rows carry no request id: when other clients' requests finish alongside,
  the rows whose token counts match are used, or the run has no engine
  figures (counted as `engine_misses`). DeepSeek's ds4 engine does not count
  expert hits, so it shows `-` there.
- **Benchmark output in tables.** Each run is a row of a box-drawn table as
  it ends (prompt and answer tokens, first token, prefill, decode, total,
  drafts kept, VRAM hit), and the results are one table of medians with a
  title line per model or profile (context, requests at once), in place of
  the separate decode, requests-at-once and long-prompt tables.
- **Benchmark: ~8K-token prompts, cold then hot runs.** The code, chat and
  agent tests now put ~8K tokens of matching context before the task (a
  Python module, sky observers' notes, a repo's file list and grep output),
  new and varied each run so no prefix cache answers it: prefill measured on
  a few dozen tokens was mostly the first token's latency. `--prompt-size N`
  changes it (`0`: the short lab prompts, which compare with the engines' lab
  scripts). Every test (each class, each long prompt, each requests-at-once
  level) runs once cold, shown but not counted, then `--runs` (2) times hot,
  whose median is its result; the results table shows both rows.
  `--cold N` (was `--warmup`, still accepted) sets the cold runs; the one
  short warmup request at the start is gone. The TUI's optional long prompt
  is now ~32K tokens.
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
