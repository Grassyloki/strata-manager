# Strata Service Manager

One GPU owner for several big-MoE model servers that each need the whole
GPU set. A small router (`strata-router.service`) owns every public port,
starts each model's own OpenAI/Anthropic-compatible frontend on 127.0.0.1,
and gives the GPUs to one model at a time: a request for another model waits
for the running turn, swaps it in, and is served. A root CLI + TUI
(`strata_manager.py`) installs and drives it.

It was built for, and is running on, a 2x V100 box serving
**DeepSeek-V4.1-Flash** (strata-dsv41), **GLM-5.3-Flash** (Project Maya) and
**Qwen3.8-Flash-Next** (Strata 0.2.x) side by side; see
[Example deployment](#example-deployment-2x-v100-32-gb). Nothing about that
box is in the code: models, engines and ports live in a registry file.

- One port per model plus a router port where the request's `"model"` picks the server
- Swap on demand, fairness grace, idle unload, pin (keepalive), hold (lend the GPUs out)
- Waits for other GPU users (e.g. Unsloth Studio) instead of killing them
- Named per-client **API keys**, managed live (no restart), usage per key
- Profiles that extend each other (`set_args`, `env`), engine-wide default args; a profile can have its
  own names and port (a 256K or another-quant variant is a profile, not another model), and shows its quant
- Requests at once per model / profile, groups of served models, a boot group
- Token history, streaming test, benchmark (decode, prefill, long context, concurrency, speculative drafts kept, MoE experts found in VRAM), doctor
- Every registry change keeps the version it replaced (`history`, `history restore N`)
- `update`: pull, test and install a new version of this code safely
- **Engine updates:** flags when an engine's GitHub upstream has a newer release
  (status, TUI header), then stages it beside the running one, promotes models
  to it and rolls them back, all reversible
- Python standard library only; no dependencies

| File | What it is |
|---|---|
| `strata_router.py` | The service (user `strata`). Owns the public ports, starts frontends, decides which model holds the GPUs, proxies (streaming included), unloads on idle, banks token counts. |
| `strata_manager.py` | The CLI + TUI (root). Installs and updates the service, switches models and profiles, pins, holds, groups, API keys, logs, history, doctor. The TUI runs every action through the CLI's parser. |
| `strata_bench.py` | `test` and `benchmark` (manager only). |
| `strata_registry.py` | The registry both share: engines, models, profiles, and how a profile becomes a run config. |
| `strata_engines.py` | Engine versions vs GitHub; stage / promote / roll back engine updates (manager only). |
| `tui_lib.py` | Curses widgets. |
| `api_tester.sh` | A whiptail API tester, seeded with the router's ports and a key. |
| `examples/` | `models.example.json` (a full registry) and a base run config to start from. |
| `tests/` | Registry unit tests + the real router against fake frontends (no GPU needed). |

## Requirements

- Linux with systemd, Python 3.11+ (standard library only), `git`, `nvidia-smi`
- One or more engines with an OpenAI-compatible frontend that takes
  `--config <run config>`: the [Strata](#engines) terminal server
  (`serve/server.py`) or Project Maya's `serve/server.py`
- A service account for the router, `strata` by default:
  `useradd --system --home-dir /srv/strata/home --shell /usr/bin/nologin strata`

## Install

```sh
# 1. The code: a root-owned checkout (the router runs what is installed from it)
git clone https://github.com/Grassyloki/strata-manager.git /opt/strata-manager
cd /opt/strata-manager

# 2. Where the registry, keys and logs live (default /srv/strata)
cp local.env.example local.env && $EDITOR local.env

# 3. A registry to start from (the example, or --from your-own.json), then make it yours
python strata_manager.py init
$EDITOR /srv/strata/manager/models.json          # engine paths, models, ports, base configs
python strata_manager.py doctor                  # every path readable by the service account?

# 4. The service: copies the router into /usr/local/lib/strata-manager, writes the unit, starts it
python strata_manager.py router install
python strata_manager.py apikey                  # the first client key was made by init
```

Everything runs as root; the router itself runs as the service account.

## Updating

On the box (from the checkout):

```sh
python strata_manager.py update --check          # what is new upstream, nothing changes
python strata_manager.py update                  # fast-forward, run the tests, check the registry
python strata_manager.py update --install        # ... and restart the router on the new code
python strata_manager.py update --ref v1.3.0     # go to a tagged release (newer or older) instead of the branch tip
python strata_manager.py update --verify         # require a good GPG/SSH signature (or STRATA_MGR_UPDATE_VERIFY=1)
```

`update` refuses to run unless the checkout is root's alone and has no local
edits, only ever fast-forwards its branch (a rewritten upstream history is
refused, not merged; only an explicit `--ref` may go back to an older release), shows the incoming commits, runs the test suite and loads the site's
registry with the new code; if either fails it goes back to the old commit
and installs nothing. The router is restarted only with `--install` (or a
later `router install`), and only if its files changed. A restart stops the
loaded model; it reloads on its next request. `router status`, `doctor` and
the TUI flag an installed copy that is older than the checkout.

Registry, keys, state and logs are not part of the code, so an update never
touches them.

### Releasing (maintainers)

1. Change the code; `python -m unittest discover -s tests` (CI runs it on every push).
2. Bump `VERSION` in `strata_registry.py`, add a `CHANGELOG.md` entry.
3. Commit, tag and push: `git tag -s v1.3.0 -m v1.3.0 && git push --follow-tags`.
   Signed tags let boxes run `update --verify`.

## Engine versions and updates

Each engine with a `source` block in the registry is compared with its GitHub
upstream: the tag its checkout is at vs the latest release (asked at most
every 6 hours, cached in `engine_versions.json`). An engine that serves a
model and is behind is flagged in `status` and in the TUI header
(`⬆ engine update`); the TUI's **Engines: versions and updates** screen lists
them all and runs the steps below.

```
python strata_manager.py engines                  # running vs latest, per engine, with the models on it
python strata_manager.py engines check            # ask GitHub now
python strata_manager.py engines stage maya       # build the latest beside the running one (or --to v1.1.93)
python strata_manager.py engines promote maya maya-1193 [--models glm] [--restart]
python strata_manager.py test glm ; python strata_manager.py benchmark glm
python strata_manager.py engines rollback glm     # back to what it ran before (every promoted model if none named)
python strata_manager.py engines prune            # drop the engine entries nothing uses (or: engines remove ENGINE...)
```

An update never changes a running engine in place:

1. **stage** makes a git worktree of the engine's checkout at the new tag in a
   new folder beside it (`dir`, e.g. `maya-{nodots}` -> `maya-1193`), re-applies
   the old checkout's uncommitted local patches (stops if they do not apply),
   downloads the release's prebuilt files (`assets`), checks them against the
   release's `SHA256SUMS` and unpacks them safely (no links, nothing outside
   the folder), makes a new venv only if the requirements file changed, and
   runs the `build` steps as the service account at low CPU/IO priority. The
   result is root-owned and read-only to the service account, and is
   registered as a **new engine entry** (`maya-1193`): no model uses it yet.
2. **promote** moves models to it. Their base configs are copied with the old
   folders swapped for the new ones (`ud-q4_k_xl-0222.json` ->
   `ud-q4_k_xl-0225.json`); every path the new configs and engine use must
   exist, or nothing changes. The registry it replaces goes to `history/`, the router reloads it,
   and a loaded model restarts on it with `--restart` (else on its next start).
   Each model remembers what it ran before.
3. **rollback** puts models back on that. Old engine folders and configs are
   never deleted.
4. **remove** / **prune** take engines no model runs on (and none would roll
   back to) out of the registry; their folders stay on disk, and the command
   says which. `history restore 1` undoes it.

The `source` block:

```json
"source": {
  "repo": "Niko1221/Strata",
  "dir": "strata-v{nodots}",
  "assets": [{"pattern": "strata-engine-*-linux-x86_64-cuda-cuda12.tar.gz", "dir": "strata-{nodots}-bin"}],
  "venv": "terminal/requirements.txt",
  "build": [["cmake", "-S", ".", "-B", "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"], ["cmake", "--build", "build"]],
  "carry_patches": true,
  "hold": "why this one waits for a lab A/B"
}
```

`checkout` defaults to the git top folder of the engine's `cwd`; `{tag}`,
`{ver}` and `{nodots}` stand for `v0.2.22`, `0.2.22` and `0222`. A held
engine is listed as `held` and staged only with `--force`. The `build`
steps run on a fresh checkout with an empty build folder, so the configure
step must name every option the running build was made with (look in its
`build/CMakeCache.txt`): Project Maya, for one, builds no GPU engine without
`-DMAYA_ENABLE_CUDA=ON`. Unauthenticated
GitHub API calls are limited to 60 an hour; `STRATA_MGR_GITHUB_TOKEN` in
`local.env` raises that.

## Security model

- **Every public port needs an API key** (`router.require_api_key`, on by
  default). The key is checked on the request headers before the body is
  read, so a client without one can neither start a swap nor make the router
  buffer a large upload. Bodies over `router.max_body_mib` (256 MiB) get 413.
- Client keys never reach the engines: the router swaps a valid client key for
  a **backend key** (`backend.key`) that only the frontends know. The
  frontends listen on 127.0.0.1 only.
- The **control API** (`/router/{load,unload,pin,hold,reload,...}`) answers
  loopback clients holding `control.token` (0600) only.
- Without a key, other machines get `/health`, a status page that names no
  models, and the web chat's static pages (which ask for the key once).
- **Code vs. data:** the router runs from `/usr/local/lib/strata-manager`,
  root-owned and read-only to the service account. `router install` and
  `update` refuse a checkout that anyone but root can write. The service
  account owns only its data folder; the manager (root) writes there with
  symlink-safe temp files and fd-relative chown.
- The unit adds `ProtectSystem=full`, `ProtectKernelTunables`,
  `ProtectControlGroups`, `RestrictRealtime`, `RestrictSUIDSGID`,
  `LockPersonality`. It leaves out what would break CUDA
  (`NoNewPrivileges`, device policies, `ProtectClock`).
- Engine updates check prebuilt downloads against the release's
  `SHA256SUMS` (refusing a release without one), unpack them without links or
  escaping paths, run builds as the service account, and leave the result
  root-owned and read-only to it.
- There is no TLS: put the router behind a TLS reverse proxy or a VPN when
  clients reach it over an untrusted network, and firewall the ports you do
  not want public.

Report a vulnerability privately (see [SECURITY.md](SECURITY.md)).

## Configuration

### local.env

Per-machine settings for the CLI, beside `strata_manager.py`, never
committed (see `local.env.example`): `STRATA_MGR_ROOT` (default
`/srv/strata`), `STRATA_MGR_DIR`, `STRATA_MGR_LOG_DIR`, `STRATA_MGR_RUN_HOME`,
`STRATA_MGR_USER`, `STRATA_MGR_PUBLIC_HOST`, `STRATA_MGR_LAB_SCRIPTS`,
`STRATA_MGR_UPDATE_VERIFY`, `STRATA_MGR_GITHUB_TOKEN`. `router install` writes the paths and the account
into the unit as `Environment=` lines, so the installed router uses the same
ones.

### The registry

`$STRATA_MGR_DIR/models.json` (`/srv/strata/manager/models.json`); start from
[`examples/models.example.json`](examples/models.example.json).

**`router`** (all optional):

| Key | Default | |
|---|---|---|
| `host` / `port` | `0.0.0.0` / `10100` | every public listener / the router port |
| `backend_host` | `127.0.0.1` | where the frontends listen |
| `require_api_key` | `true` | keys from `api_keys.json` on every API request |
| `allowed_hosts` | `[]` | without keys: extra DNS names clients use (DNS-rebinding check) |
| `default_model` | `""` | the model for a router-port request that names none (else the loaded one) |
| `idle_unload_s` | `300` | unload after this long without a request (0 = never) |
| `swap_grace_s` | `60` | the owner keeps taking requests this long after it loaded, then hands over |
| `gpu_wait_s` / `gpu_free_mib` | `1800` / `1500` | wait for other GPU users; a GPU is free below this |
| `queue_timeout_s` / `load_timeout_s` / `unload_wait_s` | `3600` / `1800` / `600` | |
| `fail_backoff_s` | `30` | after a failed load, refuse that model this long |
| `parallel` | `4` | requests each model runs at once (1..8) |
| `max_body_mib` | `256` | largest request body |

**`engines`**: how to start one family of frontends: `python`, `server`
(script or `-m module`), `cwd`, `engine_arg`, `api` (`strata` or `maya`),
optional `extra_args`, `parallel_arg` (Maya: `--parallel`), and
`default_args` (`{"--flag": "value"}` put into every run config of that
engine whose base config lacks the flag).

**`models`**: one public model each: `name`, `model_id`, `aliases`,
`engine`, `port`, `backend_port`, `gpus`, `default_profile`, `profiles`,
optional `parallel` and `idle_unload_s`.

**Profiles**: a base **run config** (the JSON every frontend takes with
`--config`: `exe`, `args`, `env`, `tokenizer`, `model_name`, ...; see
`examples/configs/`) plus edits, optionally `extends` another profile:

```json
"full": {"desc": "prod with all 6 routed experts", "extends": "prod", "set_args": {"--experts": "6"}},
"fast": {"extends": "maya-m", "env": {"MAYA_GLM_ROUTE_AFFINITY": "0.2"}}
```

`set_args` values: a string sets the flag's value, `true` makes it a bare
switch, `null` removes it. `env` values: `null` removes the variable. A
profile may also add `server_args` (frontend flags), `idle_unload_s` and
`parallel`. Relative `config` paths are under `$STRATA_MGR_DIR`.

A profile's `quant` (e.g. `"UD-Q4_K_XL"`, `"Maya-M"`) is shown wherever
profiles are listed or picked, in `/v1/models` and in benchmark results.
Without one it is read from the base config's model file or pack name
(`--native`, `--model`, `--pack`, `--glm-pack`: `dsv41-ud-q8_k_xl` ->
`UD-Q8_K_XL`); a profile with its own `config` does not inherit it. Next to
it is the model the profile runs: its `weights` (e.g. `"deepseek-v4.1f-1214"`),
else the GGUF file's name before the quant (`Qwen3.8-Flash-Next`), else the
base config's `model_name`. Set `weights` where the engine reads a pack or
its `model_name` must be a catalog name rather than the real release.

**Variants as profiles.** A profile with `names` and/or a `port` of its own
is something clients can ask for, like a model:

```json
"best-256k": {"extends": "best", "set_args": {"--max-context": "262144"},
              "names": ["qwen3.8-flash-next-256k", "flashnext-256k"], "port": 10133}
```

A request naming one of those names (on the router port or the model's own
port), or sent to the profile's port, runs that profile. The model's own
names run its own profile (the one `start`/`restart --profile` set). When the
loaded model runs another profile than a request wants, it is a swap like
one to another model: the running requests finish, the frontend restarts with
the profile, the model loads again; the fairness grace applies the same way.
The model's own profile does not change: `status` shows `256k (set: best)`.
Names must be unique across models and profiles; the variants share one
`backend_port` and one frontend. `GET /v1/models` lists each named profile
with its context window and quant.

**History.** Every registry change (CLI, TUI, engines, `profiles --edit`)
copies the version it replaces to
`$STRATA_MGR_DIR/history/` (the newest 100 kept). `history` lists them,
`history diff N` shows what changed since, `history restore N` puts one back
and reloads the router.

When the router starts a model it writes the result to `run/<model>.json`:
the engine log goes to `<log dir>/<model>-engine.log`, the listen settings
are dropped, `allowed_hosts` and `gpu` are added. That file is regenerated on
every start, so edit profiles, not `run/`.

`profiles MODEL --add NAME [--extends P | --config FILE] --arg=--flag=value --env K=V --desc ...`
adds one from the CLI, `--default` changes the default, and `--edit` opens
the registry in `$EDITOR` and reloads the router.

## Clients and API keys

| Port | Serves |
|---|---|
| router port (10100) | the request's `"model"` picks the server (any name or alias; `GET /v1/models` lists them with their context window) |
| each model's `port` | that model, whatever `"model"` says (handy for Claude Code, Open WebUI, ...); a profile's own name picks that profile |
| a profile's `port` | that profile of its model, whatever `"model"` says |
| `backend_port`s | the frontends, 127.0.0.1 only |

Everything the frontends serve passes through: OpenAI `/v1/chat/completions`,
`/v1/responses`, Anthropic `/v1/messages`, the web chat at `/`, `/metrics`.
Send the key as `Authorization: Bearer <key>` (OpenAI SDKs) or
`x-api-key: <key>` (Anthropic SDKs, Claude Code's `ANTHROPIC_API_KEY`). With
a key any host name works (name, IP, tunnel).

```
python strata_manager.py apikey                      # list: name, masked key, last used, requests, tokens, from where
python strata_manager.py apikey new analyst          # a key per client; prints it + base URLs / env vars / curl
python strata_manager.py apikey show analyst         # the full key again, with the client setup
python strata_manager.py apikey rename analyst lab-analyst
python strata_manager.py apikey revoke analyst       # 401 from its next request (the last key can't go)
```

The router re-reads `api_keys.json` (0600, owner the service account) when it
changes, so nothing restarts and nothing unloads. Give each client its own
key: the usage columns tell you who still uses one before you revoke it.
With a key, Maya's model download and delete endpoints work over the network
too. `"require_api_key": false` turns keys off (the frontends' Host check is
then back; add names to `router.allowed_hosts`); that needs `router restart`.

## Metrics (Telegraf / InfluxDB)

`GET /router/metrics` on the router port returns everything worth graphing
as InfluxDB line protocol, for Telegraf's `inputs.http` (loopback needs no
key; from elsewhere it takes a client key, like `/router/status`).
`strata_manager.py metrics telegraf --install` writes
`/etc/telegraf/telegraf.d/strata-manager.conf` (from
`examples/telegraf-strata.conf`, with your router's port) and reloads
Telegraf. It also turns on `inputs.nvidia_smi` for the GPUs' own numbers
(utilization, memory, power, temperature, clocks, VRAM per process).
`strata_manager.py metrics` prints what Telegraf will get.

| Measurement | Tags | Fields |
|---|---|---|
| `strata_router` | | `owner` (the model on the GPUs), `loaded`, `swapping`, `held`, `inflight`, `waiting`, `models_enabled`, `uptime_s`, `version` |
| `strata_model` | `model`, `engine`, `profile` | `state`, `loaded`, `enabled`, `pinned`, `weights`, `quant`, `inflight`, `waiting`, `requests`, `parallel`, `idle_left_s`, `loaded_for_s`, `tokens_in`/`tokens_out` (all-time); while its frontend runs: `tok_s` (now; 0 when idle), `tok_s_mean`, `prefill_tok_s_mean`, `phase`, `engine_running`/`_waiting`/`_queued`, `slots_busy`, `generated`, `prompt_tokens` |
| `strata_engine` | `model`, `engine` | the frontend's counters since it started: `requests`, `prompt_tokens`, `reused`, `output_tokens`, `drafts_offered`, `drafts_accepted`, `prompt_ms`, `decode_ms` |
| `strata_experts` | `model` | a loaded MoE model's experts, from its engine log: `experts_vram_pct` (the share held in VRAM, all GPUs together), `experts_resident`, `experts_total`; after its first answer `expert_hit_pct` (the last answer's expert lookups the VRAM cache had), and on Strata `expert_hits`, `expert_lookups` |
| `strata_gpu` | `gpu`, `model` | the loaded model's PCIe traffic, `pcie_rx_mb_s`, `pcie_tx_mb_s` (nvidia-smi has none) |
| `strata_client` | `client` (the key's name) | `inflight`, `requests`, `answers`, `errors`, `tokens_in`, `tokens_out`, `tokens_cached`, `last_used`, `active` (0: revoked) |
| `strata_client_model` | `client`, `model` | `answers`, `errors`, `tokens_in`, `tokens_out`, `tokens_cached` |
| `strata_request` | `model`, `profile`, `client`, `endpoint`, `status`, `stream` | one point per model request, at its end: `tokens_in`, `tokens_out`, `tokens_cached`, `duration_s`, `wait_s` (for its turn on the GPUs), `status_code`; with llama.cpp timings (Strata/Maya chat completions): `decode_tok_s`, `prefill_tok_s`, `prompt_ms`, `decode_ms` |

The router reads each answer's token usage as it passes through (OpenAI chat
and completions, Anthropic messages, OpenAI responses, Ollama; streamed or
not), so tokens are counted per client: the frontends only know totals.
Without keys every request is the client `anonymous`. Token and request
counters only grow (they are kept in `key_usage.json` and `tokens.json`
across restarts): graph them with `non_negative_derivative(…, 1m)`; the
`strata_engine` ones restart at 0 with the frontend, which that also
handles. Each finished request is sent on every scrape for `?window=`
seconds (default 60) with its own nanosecond time, so the window must cover
the scrape interval, and the input needs `precision = "1ns"` (the example has
it): Telegraf's default rounds to the second, and two requests ending in the
same second would then overwrite each other.

The engines' hit rates do not count the same things: Strata's leaves out the
experts its GPU read over PCIe or from the other GPU (its log line has that
count too), so do not compare `expert_hit_pct` between engines. DeepSeek
split by tensor parallel holds a part of each expert on every GPU;
`experts_resident` and `experts_total` count whole ones.

```sql
-- InfluxQL: output tokens per minute by client, and decode speed by model
SELECT non_negative_derivative(last("tokens_out"), 1m) FROM "strata_client" WHERE $timeFilter GROUP BY time($__interval), "client"
SELECT mean("decode_tok_s") FROM "strata_request" WHERE $timeFilter GROUP BY time($__interval), "model"
```

## How the GPUs are shared

- A request for a model that is not loaded **waits**. The router waits for
  the loaded model's running request(s), unloads it (the frontend's
  `/unload`, or Maya's `/models/unload`; it stops the process if that fails),
  waits until the GPUs are free, and loads the requested model.
- **Other GPU users** (e.g. Unsloth Studio) may hold the GPUs. The router
  waits for them (up to `gpu_wait_s`), never kills them, and shows who holds them.
- **Fairness:** while another model waits, the loaded one keeps taking new
  requests for `swap_grace_s` after it loaded, then drains and hands over.
  The oldest waiting request decides which model is next.
- **Idle unload** after `idle_unload_s` without a request.
- **Pin** (`keepalive`): never idle-unloaded, never swapped out. Requests for
  other models get `503` until it is unpinned.
- **Hold:** unloads and refuses every load (`503` + `Retry-After`) for a
  while. Use it before lab work or to lend the GPUs out.
- Strata frontends run all the time with `--lazy` (their web chat and
  `/v1/models` answer while unloaded). Maya loads as soon as it starts, so a
  Maya model's frontend is started by its first request; until then the
  router answers its `/health`, `/v1/models` and pages itself.
- A crashed Strata frontend is restarted (backoff 5 s .. 5 min). A failed
  load refuses that model for `fail_backoff_s` with the reason.

A swap costs a full load (30-50 s for these models), so two clients
alternating between models will mostly wait. Pin the model they share, or
group them by time.

## Requests at once (parallel)

The router never queues requests for the loaded model; the engine behind it
decides how many it runs at once: `router.parallel` (default 4) for every
model, a model's own `"parallel"` over that, a profile's over both (1..8).

| Engine | How it is passed | What it does |
|---|---|---|
| Strata | `"parallel": N` in the run config; the frontend gives the engine `--parallel N` or `--batch N` | decodes the conversations in one pass; a request alone stays on the fast solo path |
| Maya | the engine's own `--parallel N` (`"parallel_arg"` in the engine entry) | holds the conversations, which take turns (no throughput gain, but a short request no longer waits behind a long one) |

Each slot keeps its own context state, which comes out of the expert cache's
VRAM. A Strata engine runs fewer slots when they do not fit and says so;
`status` and the TUI then show "engine took N". **KV streaming** (Strata
`--kv-resident 32768`, Maya `--kv-streaming on`, set as engine
`default_args`) keeps only the attention's last 32K cells per slot in VRAM.

```
python strata_manager.py parallel                     # each model: at once, where it comes from, how it is passed
python strata_manager.py parallel glm 1               # one at a time
python strata_manager.py parallel deepseek 4 --now    # and restart the loaded model right away
python strata_manager.py parallel flashnext 1 --profile best
python strata_manager.py parallel deepseek default    # follow router.parallel again
python strata_manager.py parallel --default 4
```

A change restarts the frontends of models that are not loaded (cheap); a
loaded model keeps its setting until it restarts (`--now`, or `restart`).

## Usage

```
python strata_manager.py                     # TUI: the active model(s), GPUs, CPU/RAM, tokens; every action
python strata_manager.py status [-v]
python strata_manager.py load glm            # swap a model onto the GPUs now
python strata_manager.py load flashnext-256k # ... or one of its named profiles (its own profile stays as it is)
python strata_manager.py unload              # free the GPUs
python strata_manager.py restart deepseek --profile full     # switch profile (restarts its frontend)
python strata_manager.py keepalive flashnext [--off]         # pin / unpin
python strata_manager.py hold --for 2h --reason "lab run"   # ... and `hold --off`
python strata_manager.py start|stop glm      # serve / stop serving (opens / closes its port)
python strata_manager.py test glm            # one streamed request (loads it if needed)
python strata_manager.py benchmark glm --profile maya-m --profile maya-l [--prompt-tokens 32000]   # ~8K prompts, 1 cold + 2 hot runs a test
python strata_manager.py benchmark flashnext --profile best --profile best-256k --prompt-tokens 32000 --prompt-tokens 200000
python strata_manager.py benchmark deepseek --no-decode --concurrency 1 --concurrency 2
python strata_manager.py settings deepseek --profile full   # full command, engine args, env
python strata_manager.py tokens [--poll]
python strata_manager.py logs router|deepseek [--engine] [-f]
python strata_manager.py groups save 2 --name "..." ; groups restore 2 ; autostart set 2
python strata_manager.py apikey [new|show|rename|revoke NAME]
python strata_manager.py metrics [--window 60]          # what Telegraf scrapes; `metrics telegraf [--install]`
python strata_manager.py parallel [MODEL N|default] [--default N] [--now]
python strata_manager.py doctor
python strata_manager.py update [--check] [--install] [--ref TAG] [--verify]
python strata_manager.py engines [check|stage ENGINE|promote OLD NEW|rollback [MODEL...]|remove ENGINE...|prune]
python strata_manager.py history [diff N|restore N]       # earlier registry versions
python strata_manager.py router install|uninstall|start|stop|restart|status|logs
python strata_manager.py --version
```

## Groups and boot

A group slot (1-8) saves the set of served models with their profiles, pins
and (with `--preload`) the loaded one. At the first start after a boot, the
router applies the **boot slot** (`autostart set N`). On any other start, or
with no boot slot, it restores the last state. `init` saves slot 1 = every
model with its default profile, unloaded, as the boot slot.

## Layout

```
$STRATA_MGR_DIR/                  (default /srv/strata/manager, owned by the service account)
  models.json     registry          groups.json   group slots + boot slot
  history/        the registry versions changes replaced (`history`)
  configs/        base run configs   run/          generated run configs
  state.json      the router's state (served, profile, pin, hold)
  tokens.json     token history      bench/        benchmark results
  control.token   the control API's token (0600)
  api_keys.json   the clients' API keys (0600)   key_usage.json  per key: requests, last used
  backend.key     the router's key for the frontends (0600)
$STRATA_MGR_LOG_DIR/              router.log, <model>.log (frontend), <model>-engine.log
/usr/local/lib/strata-manager/    the installed router + VERSION (root-owned; `router install`)
/etc/systemd/system/strata-router.service
```

## Gotchas

- Restarting the service (`router install` / `restart`) stops every frontend
  and engine (they share its cgroup).
- `/v1/models` on the router port reports the context window each profile
  runs with (`context_length` / `max_model_len`, from `--max-context`), so
  clients that size prompts from it stay inside it.
- A client that times out during a swap gets nothing. Raise its timeout, or
  `load` the model first.
- The frontends' web pages can change their run config (`/config`). That
  writes `run/<model>.json`, which the next start regenerates. Make lasting
  changes in a profile.
- Lab servers started by hand must stay off the router's ports; list their
  scripts in `STRATA_MGR_LAB_SCRIPTS` and `doctor` checks them. Run
  `hold --for 2h` before lab work that needs the GPUs.

## Engines

The router starts whatever the registry's engines say; it was written for:

- **Strata** (strata-dsv41 and the 0.2.x prebuilt CUDA 12 engine with its
  terminal server): `api: "strata"`, frontends run `--lazy`, take
  `"parallel"` in the run config.
- **Project Maya** (`maya` binary + `serve/server.py`): `api: "maya"`,
  `parallel_arg: "--parallel"`.

## Example deployment (2x V100 32 GB)

The registry in `examples/` is this box's, with paths moved to `/srv`:
DeepSeek-V4.1-Flash UD-Q8_K_XL on strata-dsv41 (tp 2, 128K, `prod-1m`
profile for 1M), GLM-5.3-Flash Maya-M on Project Maya (64K, `maya-m-1m`),
Qwen3.8-Flash-Next UD-Q4_K_XL on Strata 0.2.22 with DFlash2 drafting and GPU1
as an NVLink peer expert tier (64K, plus a `best-256k` profile with its own
name and port so a client picks the window by name). Base PCIe 3.0 x8 per card, 500 GB RAM.

Decode, one request (tok/s, code / chat / agent):

| | |
|---|---|
| DeepSeek prod | 35.9 / 27.8 / 33.5 |
| GLM maya-m | 38.5 / 39.3 / 41.3 |
| Flash-Next 64K / 128K / 256K | 126 / 102 / 123, 129 / 98 / 129, 127 / 97-100 / 125-134 |

Long prompts (prefill tok/s, time to first token):

| | DS prod-1m | GLM maya-m-1m | Flash-Next 256K |
|---|---|---|---|
| ~25-32K | 292 (85 s) | 786 (34 s) | 1.91K |
| ~100K | 408 (4.1 min) | 873 (2.0 min) | 54 s |
| ~200K | 406 (8.3 min) | 887 (4.0 min) | 105 s |
| ~1.0M | 339 (49 min) | 681 (24.5 min) | - |

Flash-Next 256K with 4 requests at once, with and without KV streaming
(combined tok/s / each stream / first token):

| | 4 at once | 4 at once + KV streaming |
|---|---|---|
| slot VRAM / expert cache slots | 14.6 GiB / 1691 | **3.8 GiB / 6318** |
| decode alone, code/chat/agent | 107 / 89 / 109 | 124 / 95 / 122 |
| 32K prompt: prefill / decode after | 918 / 73 | 1591 / 77 |
| 4 clients | 115 / 33 / 1.2 s | 119 / 33 / 1.1 s (max 1.9 s) |

Without streaming, 4 slots starve the expert cache (hit rate 36-72% instead
of 94-97%). On these cards more requests at once is about **fairness, not
throughput**: the combined rate stays near one stream's, but the second to
fourth clients start in ~1-2 s instead of waiting for the first answer.
Flash-Next's batch slots are carved after its expert cache is sized, so its
profiles keep `--vram-reserve-mib` 1536-2048 back (under 512 MiB free the
driver may page VRAM out and decode collapses).

## History

Forked from the Unsloth Service Manager; the earlier qwen35moe GGUF path
(requant, expert-tier planner) is in git history before the router rewrite.

## License

MIT, see [LICENSE](LICENSE).
