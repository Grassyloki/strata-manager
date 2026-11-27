# Strata Service Manager

A control plane for the big-MoE servers on AiBox: **DeepSeek-V4.1-Flash**,
**GLM-5.3-Flash** and **Qwen3.8-Flash-Next**. They run on three different
engines (strata-dsv41, Project Maya, Strata 0.2.20), and each of them needs
both V100s. So one of them holds the GPUs at a time, and a request for another
one swaps it in.

Two parts:

| File | What it is |
|---|---|
| `strata_router.py` | The service (`strata-router.service`, user `strata`). Owns every public port, starts each model's own frontend on 127.0.0.1, decides which model holds the GPUs, proxies requests (streaming included), unloads on idle, banks token counts. Standard library only. |
| `strata_manager.py` | The CLI + TUI (root). Installs the service, switches models and profiles, pins, holds, groups and the boot group, test, benchmark, logs, token history, doctor. |
| `strata_registry.py` | The registry both share: engines, models, profiles, and how a profile becomes a run config. |
| `tui_lib.py` | Curses widgets (same as the Unsloth manager's). |
| `api_tester.sh` | whiptail API tester, seeded with the router's ports. |
| `tests/` | `python tests/test_logic.py`: registry unit tests + the real router against fake frontends (no GPU). |

Forked from the Unsloth Service Manager; the earlier qwen35moe GGUF path
(requant, expert-tier planner, `patches/`) is in git history before the
`strata-router` branch.

## Ports

| Port | Serves |
|---|---|
| **10100** | the router: the request's `"model"` picks the server (`GET /v1/models` lists them; a request naming no model goes to the loaded one, else `default_model`) |
| **10105** | DeepSeek-V4.1-Flash (`deepseek-v4.1-flash`, also `deepseek`, `dsv41`, `ds`) |
| **10120** | GLM-5.3-Flash (`glm-5.3-flash`, also `glm`, `maya`) |
| **10130** | Qwen3.8-Flash-Next, 64K context (`qwen3.8-flash-next`, also `flashnext`, `qwen3.8`) |
| **10132** | Qwen3.8-Flash-Next 128K (`qwen3.8-flash-next-128k`, also `flashnext-128k`) |
| **10133** | Qwen3.8-Flash-Next 256K (`qwen3.8-flash-next-256k`, also `flashnext-256k`) |
| 10151-10155 | the frontends, 127.0.0.1 only (the router's backends) |

The 128K and 256K models are Flash-Next's `best` setup with a longer
`--max-context` (256K is the model's native window). They are separate
models, so a client picks the window by name; like every model they take the
GPUs in turn, so switching between them is a ~30 s reload.

Measured 2026-11-24 (`benchmark flashnext flashnext-128k flashnext-256k`):
the longer window costs nothing measurable. The KV cache is small (12 of 48
layers are full attention, int8), so the expert cache only shrinks from 8192
slots to 7892 (128K) and 7265 (256K), and its hit rate stays ~97%.

| | 64K | 128K | 256K |
|---|---|---|---|
| decode code / chat / agent (tok/s, mean of 2) | 126 / 102 / 123 | 129 / 98 / 129 | 127 / 97-100 / 125-134 |
| prefill at 8K / 32K / 56K | 1.68K / 1.93K / 2.00K | 1.62K / 1.92K / 1.99K | 1.52K / 1.91-1.94K / 1.98K |
| 100K prompt: time to first token, then decode | - | 54 s, 110 tok/s | 55 s, 98 tok/s |
| 200K prompt | - | - | 105 s, 105-108 tok/s |
| load | 30 s | 31 s | 26-31 s |

Single decode runs vary by +-15% (speculative decoding), so the differences
in the table are noise. (These were measured one request at a time with the
256K model at `--vram-reserve-mib 768`; since 2 at once the Flash-Next
profiles keep 1536/2048 MiB back, see "Requests at once".) Below 512 MiB free
the driver may page VRAM out and decode would collapse.

### 1M context (DeepSeek, GLM)

DeepSeek-V4.1-Flash and GLM-5.3-Flash are both trained for 1,048,576 tokens
(DS: `max_position_embeddings`, YaRN 64K x16; GLM: the GGUF's
`context_length`). The profiles `deepseek/prod-1m` and `glm/maya-m-1m` are
`prod` / `maya-m` with `--max-context 1048576`. They are profiles, not
separate models, so a client gets 1M only while that profile is the one
running (`restart deepseek --profile prod-1m`).

The cost is small. DS's KV (compressed attention) grows from ~0.25 GB to
~1.9 GB for 2 at once, so the VRAM expert cache drops from 1999 to 1891
slots (~890 MiB stays free per GPU). GLM keeps 32K cells per layer in VRAM
and streams the rest of the KV from host RAM (`--kv-streaming on`).

Measured 2026-11-25 (`benchmark MODEL --profile ... --prompt-tokens ...`,
plus one ~1.0M prompt each). Times where another client's request swapped
the GPUs away have the swap's wait taken out:

| | DS prod (128K) | DS prod-1m | GLM maya-m (64K) | GLM maya-m-1m |
|---|---|---|---|---|
| decode code / chat / agent (tok/s) | 35.9 / 27.8 / 33.5 | 37.2 / 27.4 / 32.7 | 38.5 / 39.3 / 41.3 | 37.2 / 37.7 / 39.1 |
| ~25K prompt: prefill tok/s (TTFT) | 289 (85 s) | 292 (85 s) | 865 (30 s) | 786 (34 s) |
| ~100K | - | 408 (4.1 min) | - | 873 (2.0 min) |
| ~200K | - | 406 (8.3 min) | - | 887 (4.0 min) |
| ~400K | - | 387 (17.5 min) | - | 873 (8.2 min) |
| ~730K (DS 714K, GLM 753K) | - | 365 (32.6 min) | - | 778 (16.1 min) |
| ~1.0M (DS 1,000,273, GLM 1,001,974) | - | 339 (49 min) | - | 681 (24.5 min) |
| decode after the long prompt (tok/s) | 23 | 22-23 to 400K, 22 at 714K, 20 at 1M | 27 | 25-26 to 431K, 21.5 at 753K, 18.9 at 1M |
| load | 39-51 s | 47-50 s | 47-107 s | 42-51 s |

The answers at 1M were correct (both found the right records). The
benchmark filler comes out at ~0.79 (DS) / ~0.84 (GLM) of the token count it
aims for, so ask for ~1.26M / ~1.2M to get 1M. DS's 1M first token (49 min)
is close to the 3600 s socket timeout in the router's proxy and in the
benchmark; Maya sends keep-alives every 10 s while reading, but a slower DS
read (e.g. both slots busy with long prompts) could reach it.

All public ports listen on 0.0.0.0 and need the **API key**
(`strata_manager.py apikey` shows it), sent as `Authorization: Bearer <key>`
(OpenAI SDKs) or `x-api-key: <key>` (Anthropic SDKs, Claude Code's
`ANTHROPIC_API_KEY`). With the key, any host name works (`aibox`,
`aibox.example.lan`, the IP, a tunnel). A per-model port takes any `"model"`
name (Claude Code, Open WebUI, ...);
everything the frontend serves passes through: OpenAI `/v1/chat/completions`,
`/v1/responses`, Anthropic `/v1/messages`, the web chat at `/`, `/metrics`.

`http://aibox:10100/` is a status page; `/router/status` is the same as JSON.

### API keys

Manage them in the TUI (**API keys**) or with `apikey`:

```
python strata_manager.py apikey                      # list: name, masked key, last used, requests, from where
python strata_manager.py apikey new analyst          # a key per client; prints it + base URLs / env vars / curl
python strata_manager.py apikey show analyst         # the full key again, with the client setup
python strata_manager.py apikey rename analyst lab-analyst
python strata_manager.py apikey revoke analyst       # 401 from its next request (the last key can't go)
```

Changes apply on the next request: the router re-reads
`/mnt/stor1/strata/manager/api_keys.json` (0600, owner strata) when it
changes, so nothing restarts and nothing unloads. Give each client its own
key: the usage columns then tell you who still uses a key before you revoke
it, and revoking one doesn't break the others.

- The router checks the client's key before anything else, so a request
  without one can't start a swap. It then swaps the client's key for the
  **backend key** (`backend.key`), which is all the frontends know: client
  keys never reach them, and a frontend with a key skips its Host-name
  (DNS-rebinding) check.
- Without a key: `/health`, the router's status page, and the web chat's
  pages and files (the web chat asks for the key once and sends it). On the
  box itself `/router/status` also works without one (the manager reads it).
  Everything else (`/v1/*`, `/api/*`, `/metrics`, every POST) answers `401`.
- With a key, Maya's model download and delete endpoints work over the
  network too, as Maya allows them with a key.
- `"require_api_key": false` in the registry's `router` block turns keys off
  (then the frontends' Host check is back; add extra names to
  `router.allowed_hosts`). That one needs `router restart`.

## How the GPUs are shared

- A request for a model that is not loaded **waits**. The router waits for
  the loaded model's running request(s), unloads it (the frontend's
  `/unload`, or Maya's `/models/unload`; it stops the process if that fails),
  waits until the GPUs are free, and loads the requested model. A swap takes
  about 50 s.
- **Unsloth Studio** may hold the GPUs. The router waits for it (up to
  `gpu_wait_s`, 30 min), never kills it, and shows who holds them.
- **Fairness:** while another model waits, the loaded one keeps taking new
  requests for `swap_grace_s` (60 s) after it loaded, then drains and hands
  over. The oldest waiting request decides which model is next.
- **Idle unload:** after `idle_unload_s` (300 s) without a request, the
  loaded model is unloaded, so the GPUs are free for Studio and the rest.
- **Pin** (`keepalive`): never idle-unloaded, never swapped out. Requests for
  other models get `503` with a message until it is unpinned.
- **Hold:** unloads and refuses every load (`503` + `Retry-After`) for a
  while. Use it before lab work or to lend the GPUs out.
- Strata frontends run all the time with `--lazy` (their web chat and
  `/v1/models` answer while unloaded). Maya loads as soon as it starts, so
  GLM's frontend is started by its first request, and until then the router
  answers GLM's `/health`, `/v1/models` and pages itself.
- A crashed Strata frontend is restarted (backoff 5 s .. 5 min). A failed
  load refuses that model for `fail_backoff_s` (30 s) with the reason.

Swapping costs ~50 s of load each time, so two clients alternating between
models will mostly wait. Pin the model they share, or group them by time.

## Requests at once (parallel)

The router never queues requests for the loaded model; the engine behind it
decides how many it runs at once. Every model runs **4 at once** by default
since 2026-11-25 (2 before; `router.parallel` in the registry, see "4 at once
and KV streaming" below); a model's own `"parallel"` wins over
that, and a profile's over both (1..8; 1 = one at a time, the rest wait their
turn).

| Engine | How it is passed | What 2 at once does |
|---|---|---|
| Strata (DeepSeek, Flash-Next) | `"parallel": N` in the run config; the frontend gives the engine `--parallel N` (DeepSeek) or `--batch N` | decodes both conversations in one pass; a request alone stays on the fast solo path (with its drafts), a second one moves both into batch slots |
| Maya (GLM) | the engine's own `--parallel N` (`"parallel_arg"` in the engine entry) | GLM-5.3 (glm-dsa) holds both conversations but they take turns: no throughput gain, but a short request no longer waits behind a long one |

Each slot keeps its own context state, which comes out of the expert cache's
VRAM (Flash-Next: ~0.75 GB at 64K, ~3 GB at 256K; DeepSeek ~0.17 GB at 128K).
A Strata engine runs fewer slots when they do not fit and says so; `status`
and the TUI then show "engine took N".

Measured 2026-11-24 (`benchmark ... --no-decode --concurrency 1 --concurrency 2`,
300-token answers, median of 2; combined tok/s / each stream / first token):

| Model | 1 at once, 2 clients | 2 at once, 1 client | 2 at once, 2 clients |
|---|---|---|---|
| DeepSeek | 30 / 32 / 6.3 s (max 12 s) | 33 / 36 / 0.8 s | 32 / 20 / 1.4 s |
| GLM Maya-M | 32 / 37 / 5.7 s (max 10 s) | 33 / 38 / 1.2 s | 37 / 21 / 1.8 s |
| Flash-Next 256K | 96 / 107 / 2.1 s (max 4 s) | 100 / 114 / 0.4 s | 96 / 55 / 0.6 s |
| Flash-Next 128K / 64K | | 106 / 121, 107 / 120 | 97 / 56, 99 / 57 |

So on these V100s 2 at once is about **fairness, not throughput**: the
combined rate stays where one stream was (the experts are mostly read from
the peer GPU or RAM, and two conversations route to different ones), but the
second client starts in ~1-2 s instead of waiting for the first answer, and a
request alone runs as fast as before. The slots cost expert cache (Flash-Next
256K: 7265 -> 4266 slots; hit rate stayed 94-97%).

Flash-Next's batch slots are carved *after* its expert cache is sized, so with
the engine's default reserve the cards ended with 37-423 MiB free (under 512
MiB the driver may page VRAM out). The Flash-Next profiles therefore keep
`--vram-reserve-mib` 1536 (64K/128K) and 2048 (256K) back: ~1 GB stays free
with both slots in use.

### 4 at once and KV streaming (2026-11-25)

A slot's VRAM is **static**: the engine carves every slot at start, sized for
the whole `--max-context`, busy or not. The engine's dynamic option,
`--kv-grow` (KV takes VRAM only as the context grows), needs a single GPU, so
it is off the table with Flash-Next's `--peer-device`. **KV streaming** is the
way out: only the attention's last 32K cells per slot stay in VRAM and the rest
lives in pinned RAM. At 256K a slot then takes 0.95 GiB instead of 3.65 GiB
(plus 3.1 GiB of pinned RAM each).

It is an engine default now: an engine entry's `"default_args"` go into every
run config of that engine whose base config does not set the flag, so every
existing and new profile gets them. A profile can still change the value or
drop it (`--arg=--kv-resident=none`).

| Engine | `default_args` | Note |
|---|---|---|
| strata-0220 (Flash-Next) | `--kv-resident 32768` | a context of 32K or less is not streamed |
| maya (GLM) | `--kv-streaming on` | already in both base configs |
| strata-dsv41 (DeepSeek) | none | the engine has no such flag; its KV is small (0.12 GB per extra conversation at 128K, 0.97 GB at 1M) |

Flash-Next 256K, measured 2026-11-25 (400-token answers, median of 2;
combined tok/s / each stream / first token):

| | 2 at once (old) | 3 at once | 4 at once | 4 at once + KV streaming |
|---|---|---|---|---|
| slot VRAM / expert cache | 7.3 GiB / ~4266 | 11.0 GiB / 2980 | 14.6 GiB / 1691 | **3.8 GiB / 6318** |
| decode alone, code/chat/agent | 119 / 95 / 127 | 113 / 94 / 120 | 107 / 89 / 109 | 124 / 95 / 122 |
| 32K prompt: prefill / decode after | 1587 / 79 | 1904 / 73 | **918** / 73 | 1591 / 77 |
| ~98K prompt: prefill / decode after | 2026 / 107 | | | 1798 / 111 |
| 3 clients | 99 / 62 / 0.9 s (max 7.5 s) | 113 / 47 / 0.9 s | | 110 / 44 / 0.9 s (max 1.4 s) |
| 4 clients | 101 / 58 / 4.2 s (max 8.7 s) | 114 / 45 / 1.1 s (max 9 s) | 115 / 33 / 1.2 s | 119 / 33 / 1.1 s (max 1.9 s) |

Without streaming, 4 slots starve the expert cache (hit rate 36-72% instead
of 94-97%), which costs every request; with it a lone request is as fast as
before and the third and fourth clients start in ~1-2 s instead of ~8 s. The
one measured cost is prefill past 32K (~11% at 98K, one run).

```
python strata_manager.py parallel                     # each model: at once, where it comes from, how it is passed
python strata_manager.py parallel glm 1               # GLM one at a time again
python strata_manager.py parallel deepseek 4 --now    # 4, and restart the loaded model right away
python strata_manager.py parallel flashnext-256k 1 --profile best
python strata_manager.py parallel deepseek default    # follow router.parallel again
python strata_manager.py parallel --default 4
python strata_manager.py benchmark deepseek --no-decode --concurrency 1 --concurrency 2
```

A change restarts the frontends of models that are not loaded (cheap); a
loaded model keeps its setting until it restarts (`--now`, or `restart`).
The TUI has it as **Requests at once (parallel)**.

## Usage

```
python strata_manager.py                     # TUI: the active model(s), GPUs, CPU/RAM, tokens; every action
python strata_manager.py status [-v]
python strata_manager.py load glm            # swap GLM onto the GPUs now
python strata_manager.py unload              # free the GPUs
python strata_manager.py restart deepseek --profile full     # switch profile (restarts its frontend)
python strata_manager.py keepalive flashnext [--off]         # pin / unpin
python strata_manager.py hold --for 2h --reason "lab run"   # ... and `hold --off`
python strata_manager.py start|stop glm      # serve / stop serving (opens / closes :10120)
python strata_manager.py test glm            # one streamed request (loads it if needed)
python strata_manager.py benchmark glm --profile maya-m --profile maya-l [--prompt-tokens 8000]
python strata_manager.py benchmark flashnext flashnext-128k flashnext-256k \
       --prompt-tokens 32000 --prompt-tokens 100000 --prompt-tokens 200000   # compare models; long sizes
                                    # past a model's context are skipped; each long prompt is new text
python strata_manager.py settings deepseek --profile full   # full command, engine args, env
python strata_manager.py tokens [--poll]
python strata_manager.py logs router|deepseek [--engine] [-f]
python strata_manager.py groups save 2 --name "..." ; groups restore 2 ; autostart set 2
python strata_manager.py apikey [new|show|rename|revoke NAME]  # the clients' API keys
python strata_manager.py parallel [MODEL N|default] [--default N] [--now]   # requests at once
python strata_manager.py doctor
python strata_manager.py router install|restart|status|logs
```

## Profiles

The registry is `/mnt/stor1/strata/manager/models.json`. A profile is a base
**run config** (the JSON every frontend takes with `--config`: `exe`, `args`,
`env`, `tokenizer`, `model_name`, ...) plus edits, and it can `extends`
another profile:

```json
"full": {"desc": "prod with all 6 routed experts", "extends": "prod", "set_args": {"--experts": "6"}},
"maya-m-fast": {"extends": "maya-m", "env": {"MAYA_GLM_ROUTE_AFFINITY": "0.2"}}
```

`set_args` values: a string sets the flag's value, `true` makes it a bare
switch, `null` removes it. `env` values: `null` removes the variable. A
profile may also add `server_args` (frontend flags), `idle_unload_s` and `parallel`.

When the router starts a model, it writes the result to `run/<model>.json`:
the engine log goes to `logs/servers/<model>-engine.log`, the listen settings
are dropped, `allowed_hosts` and `gpu` are added. That file is regenerated on
every start, so edit profiles, not `run/`.

The base configs were copied by `init` from the labs on 2026-11-24, so lab
edits no longer change production:

| Model | Profile | Base | What |
|---|---|---|---|
| deepseek | **prod** | `configs/deepseek/ud-q8.json` (= `strata/configs/dsv41-ud-q8.json`) | UD-Q8_K_XL, DSpark on, tp 1, 5 experts, 16K prefill chunks, 128K ctx |
| deepseek | full | prod + `--experts 6` | full quality, a little slower |
| deepseek | prod-1m | prod + `--max-context 1048576` | the full native 1M context (see "1M context"): same decode, 1M prompt ≈ 49 min |
| glm | **maya-m** | `configs/glm/maya-m.json` | Maya-M + `MAYA_GLM_PCIE_SHARE=0.10`, 64K ctx |
| glm | maya-l | `configs/glm/maya-l.json` | Maya-L + `PCIE_SHARE=0` |
| glm | maya-m-fast | maya-m + `MAYA_GLM_ROUTE_AFFINITY=0.2` | ~50 tok/s, **lossy** |
| glm | maya-m-1m | maya-m + `--max-context 1048576` | the full native 1M context (see "1M context"): decode ~3% slower, 1M prompt ≈ 25 min |
| flashnext | **best** | `configs/flashnext/ud-q4_k_xl.json` (= `flashnext-best.json`) | UD-Q4_K_XL + DFlash2, GPU1 peer tier, kv int8, 64K ctx; KV streaming from the engine default |

`profiles MODEL --add NAME [--extends P | --config FILE] --arg=--flag=value --env K=V --desc ...`
adds one from the CLI, `--default` changes the default, and `--edit` opens
the registry and reloads the router.

## Groups and boot

A group slot (1-8) saves the set of served models with their profiles, pins
and (with `--preload`) the loaded one. At the first start after a boot, the
router applies the **boot slot** (`autostart set N`). On any other start, or
with no boot slot, it restores the last state. `init` saves slot 1 = all
three models with default profiles, unloaded, as the boot slot.

## Layout

```
/mnt/stor1/strata/manager/        (owned by strata)
  models.json     registry          groups.json   group slots + boot slot
  configs/        base run configs   run/          generated run configs
  state.json      the router's state (served, profile, pin, hold)
  tokens.json     token history      bench/        benchmark results
  control.token   the control API's token (0600)
  api_keys.json   the clients' API keys (0600)   key_usage.json  per key: requests, last used
  backend.key     the router's key for the frontends (0600)
/mnt/stor1/strata/logs/servers/   router.log, <model>.log (frontend), <model>-engine.log
/usr/local/lib/strata-manager/    the installed router (`router install` copies it: the
                                  strata account cannot read /root)
/etc/systemd/system/strata-router.service
```

The control API (`POST /router/{load,unload,enable,disable,restart,pin,hold,reload,poll}`)
answers loopback clients that send `X-Strata-Control: <control.token>`.

After editing `strata_router.py` or `strata_registry.py`, run
`router install` (doctor and the TUI flag a stale copy). It restarts the
service, which unloads whatever is loaded.

## Lab scripts

The lab servers moved off the router's ports: `glm53-lab/run-*.sh` use
**:10121** and `flashnext-lab/{run,sweep,serve-best}.sh` use **:10131**.
`flashnext-lab/stop.sh` stops lab-started servers only. The originals are
kept as `*.bak-pre-router`. The labs need the GPUs, so run
`strata_manager.py hold --for 2h` first and `hold --off` afterwards.
`tune-dsv41.sh` (:10106) and the llama.cpp harnesses (:10110) did not
collide.

## Gotchas

- Restarting the service (`router install`/`restart`) stops every frontend
  and engine (they share its cgroup).
- `/v1/models` on the router port lists the three models with the context
  window each profile runs with (`context_length` / `max_model_len`, from its
  `--max-context`); `/v1/models/<name>` answers for that model. Clients that
  size prompts from it (eval harnesses) then stay inside it: Flash-Next and
  GLM run 64K, DeepSeek 128K, Flash-Next 128K/256K as named. On a per-model
  port it is the frontend's own answer (or the router's while GLM's frontend
  is not up).
- A client that times out during a swap (~50 s, longer while Studio holds
  the GPUs) gets nothing. Raise its timeout, or `load` the model first.
- The frontends' web pages can change their run config (`/config`). That
  writes `run/<model>.json`, which the next start regenerates. Make lasting
  changes in a profile.
