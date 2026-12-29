# llm-lab

Benchmark local LLMs on one GPU, score how well they code, and publish the results to a read-only showcase
site. It runs **[Local Inference](https://localinference.alexwoodka.com)**: one RTX 3090 at its stock 350 W, that also
hosts a private chat, with every setting behind every number on the page.

- `lab/`: a Python CLI (`lab`) for the GPU host. It keeps the model and config catalog, runs the benchmarks and
  the speed test, owns the GPU lock and the hosted chat model, and publishes runs.
- `web/`: the site, Node/TypeScript (Hono + SQLite), for a separate web host, with its deploy scripts in
  `web/deploy/`. It has two listeners: public pages, and a publishing API that only the tailnet can reach.

A **model** is a base model plus a quant (two quants of Qwen3.8 27B are different models). A **config** is one set
of runtime settings for a model (context, KV-cache pool, speculative decoding and so on), referenced as
`<model>/<config>`. A **run** is one benchmark of one config; it stays local until you publish it.

## Workflow

```sh
cd lab
uv run lab doctor

# create settings to try, copied from an existing config; keys without a prefix go to params
uv run lab config new qwen3.8-27b-w4a16-autoround-fast 32k --from 64k-dflash2 --set ctx=32768
uv run lab config show qwen3.8-27b-w4a16-autoround-fast/32k --cmd

# tinker interactively (pauses the hosted model; Ctrl-C resumes it)
uv run lab serve qwen3.8-27b-w4a16-autoround-fast/32k --host 0.0.0.0

# measure chat speed → inspect → publish (the other benchmarks have their own sections below)
uv run lab bench qwen3.8-27b-w4a16-autoround-fast/32k
uv run lab runs ls --unpublished
uv run lab publish <run-dir-name-or-id>

# host the winner: it becomes the chat model
uv run lab promote qwen3.8-27b-w4a16-autoround-fast/32k

# lab mode: chat off until you turn it back on, and the site says why
uv run lab mode lab --reason training
uv run lab gpu run --label train/my-lora -- python train.py      # your own GPU work, under the lock
uv run lab mode hosting                                          # chat comes back
uv run lab mode                                                  # which mode, and since when
```

The host runs in one of two modes. **Hosting** is the default: it serves the chat, and GPU jobs pause it only while
they run. **Lab** keeps chat off for training and other work of your own. In lab mode:
- Nothing brings chat back until `lab mode hosting`: not a finished job, not `lab-recover.timer`, not a reboot (the
  hosted unit is disabled). `lab hosted start` and `lab promote` refuse and point at `lab mode hosting`.
- The homepage says "Chat is off: <reason>" for as long as lab mode lasts. The recover timer repeats that report every
  two minutes, in case the site missed it.
- `lab bench` and `lab serve` still work; they leave chat off when they finish.
- Run your own GPU work under `state/gpu.lock`, through `lab gpu run --label <name> -- <command>` (it also checks the
  power cap and waits for empty VRAM) or `flock -n lab/state/gpu.lock <command>`. The lock is what keeps a lab job
  and your script off the card at once, and `lab mode hosting` refuses while it is held, because the chat unit can't
  start until the lock is free.

Guarantees:
- A run records the exact launch command and the engine build behind it.
- Configs are hash-locked: the site refuses a config slug that is republished with different settings.
- GPU jobs take `state/gpu.lock`, stop the hosted model, wait for idle VRAM and a GPU below 45 °C, then restart the hosted model afterwards, even after a crash: `lab-recover.timer` puts chat back within two minutes. In lab mode they leave it off.
- Lab mode persists in `state/mode.json` until `lab mode hosting`, and both `lab mode` commands converge when repeated.
- GPU work refuses to start while the card's enforced power limit is above `LAB_MAX_POWER_W` (350 W by default, the 3090's stock limit).
- A dropped connection ends a GPU job the way Ctrl-C does: the model's server stops and chat comes back.
- While a benchmark or `lab serve` has the GPU, the homepage shows the chat as paused and names the model. The report is best effort and never slows a benchmark: the site probes the model's health itself.
- Published data names files, never paths or tailnet addresses: `lab publish` refuses a bundle that contains one.
- Nothing public can write. The site's pages and its publishing API are separate listeners, and only the pages are reachable through Caddy.

## How it's wired

```
visitor → Cloudflare (Access on the chat hostname only) → cloudflared → Caddy on the web host's `edge` Docker network
            SITE_HOST → llmlab-site:3000        pages only
            CHAT_HOST → llmlab-chat:3000        Caddy also requires the Access JWT header
GPU host → https://web.<tailnet>.ts.net (tailscale serve) → 127.0.0.1:3000 → site API listener (:3100)   lab publish / promote / pause
web host → https://<gpu-host>.<tailnet>.ts.net:8443 (tailscale serve) → the hosted model's server       chat, status probe
```

The chat has no login of its own: Cloudflare Access is the gate, Caddy refuses requests without Access's header, and
`check-public.sh` cuts the chat off from Caddy if it ever stops redirecting to Access. The tailnet is plumbing only; nothing public points into it.

## The chat page

The chat is Woodchat, in `web/src/chat/`. The page is the same whatever model is hosted. Only the line under the box
names the model, or says why the chat is off, so changing the model needs no work on the page.

```
browser → chat server → the hosted model's server   OpenAI-compatible: vLLM or llama.cpp
              ├─ chat.db                            every chat, in a file of its own
              └→ the site's /hosting.json           what is running, or why the chat is off
```

It is a second small server from the same code and image as the site. As a process of its own it can be cut off without
touching the site, and the public site never holds a chat.

- **The server writes the answers, not the browser.** An answer goes on when the phone locks or the tab closes, and coming
  back shows it, finished or not. A restart in the middle loses that answer but not the question.
- **The model's own launch settings decide.** The server sends the conversation without its old thinking, and no
  sampling settings or token limit.
- **It has no login.** Whoever reaches it can read every chat, so it belongs behind Cloudflare Access. It refuses changes
  that don't come from its own page, and what the model writes never becomes live HTML.

| Setting | Default | |
|---|---|---|
| `MODEL_URL` | none, required | the model's server, ending in `/v1` |
| `SITE_URL` | `http://127.0.0.1:3000` | the site, as this server reaches it. If it can't, the chat still works |
| `PUBLIC_ORIGIN` | empty | the site's public address, for the links to it |
| `DB_PATH` | `data/chat.db` | |
| `HOST`, `PORT` | `127.0.0.1`, `3200` | |

To run it, with any OpenAI-compatible server as the model:
```sh
cd web
MODEL_URL=http://127.0.0.1:8080/v1 PUBLIC_ORIGIN=http://127.0.0.1:3000 npm run dev:chat    # http://127.0.0.1:3200
INGEST_TOKEN=devtoken npm run dev                                                          # the site, in another terminal
```
Use `127.0.0.1` or `localhost` in the browser, or HTTPS. Over plain HTTP to any other address a browser doesn't say where
a request comes from, and the server refuses it.

## Engines

A config says how its model is started, in one of three ways:

| `params` has | Starts | Used for |
|---|---|---|
| `launcher` | the Qwen3.8 launcher of a pinned vLLM checkout | Qwen3.8 27B |
| `script` | another project's own start script, from one pinned commit | Qwen4 35B on vLLM, Muse Glimmer 1.5 30B on llama.cpp |
| neither | a plain `vllm serve` that the lab renders itself | any other model |

`lab config show <ref> --cmd` prints the command. `lab doctor` checks every config's checkout and weights.

### The pinned vLLM checkout

It is a clone of [syv-ai/qwen38-27b-rtx3090](https://github.com/syv-ai/qwen38-27b-rtx3090): patched vLLM 0.28.0 with a
W4A16 AutoRound checkpoint and a DFlash2 draft model.

```
~/qwen-serving -> ~/qwen-serving-bae2023      the pin; an upgrade is a NEW clone, venv and config slug, then a symlink flip
  venv/                                       its own uv venv (Python 3.12); the GPU host itself stays free of torch
  single-user/start_qwen.sh                   the Qwen3.8 launcher; the lab sets every knob as an env var
  models/ -> <models disk>/qwen-serving/models  the W4A16 weights and the DFlash2 draft
~/qwen-serving-<sha7>                         another pinned commit's own clone and venv
```

- A config pins `launcher_commit`. `lab doctor` checks the pin, the patch series, the weights, the draft and the CUDA
  toolkit; a checkout that has drifted, or that grew an `api_key.txt`, refuses to start.
- The pin also picks the checkout: `~/qwen-serving-<sha7>` when it exists and isn't what `~/qwen-serving` already
  points at, else `~/qwen-serving`. `LAB_QWEN_SERVING` pins one checkout for everything. A run records its checkout's
  GitHub origin as `launcher_repo`, so a fork's runs say so.
- The launcher binds `0.0.0.0` by default, so the lab always passes `HOST`. It never sends an API key.
- `CUDA_HOME` is part of the launch environment: flashinfer JIT-compiles kernels on a config's first boot, and through
  the `/usr/bin/nvcc` symlink it would look for CUDA headers in `/usr` and fail. Override with `LAB_CUDA_HOME`.
- The first boot of a config compiles for a few minutes; later boots take about a minute. Never wipe
  `~/.cache/vllm/torch_compile_cache` or `~/.cache/flashinfer`: an env change already recompiles what it must.
- VRAM is preallocated (`gpu_util`, a fixed KV pool), so the card must be empty before boot.

### A project's own start script

```yaml
params:
  repo: NevermindNilas/glimmer-turbo              # GitHub owner/name, recorded with each run
  commit: d5837e4df34aa265ec292a3c0cb5f7c82d5e4c98
  checkout: glimmer-turbo-d5837e4                 # in the home directory
  script: run.sh                                  # gets PORT from the environment and extra_args as arguments
  stamp: llama.cpp/.glimmer-turbo                 # a file its installer leaves in the engine it patched
  weights_env: MODELS                             # the variable it reads the weights directory from
  ctx_env: CTX                                    # and the context length
  ctx: 262144
  extra_args: [--cache-ram, '0']
```

The script picks its own flags, and `env` and `extra_args` add to them. The launch is refused if the checkout isn't at
its commit or has local changes. The script starts with a clean environment, so nothing from your shell reaches it.

These setups answer one request at a time. For the hosted chat that means two chats wait in line for each other. Muse's
chat config, `256k-dflash-chat`, keeps a prompt cache in host memory, so a long conversation isn't read again after
another chat had its turn.

### Any model: plain `vllm serve`

A config with neither key is a plain `vllm serve` that the lab renders itself. It runs the `vllm` of the pinned
checkout's venv (`launcher_commit` picks the checkout, as above), so every model shares one patched vLLM. Every flag
is rendered from the config, so vLLM's defaults never leak in. The single-user defaults are 4 slots, so
that a second chat needn't wait for the first, and prefix caching on. `ctx` and `gpu_util` have no default.

```yaml
params:
  launcher_commit: bae2023ffc98753d337d2d2041784a277599a4c4
  ctx: 32768                  # --max-model-len
  gpu_util: 0.5               # --gpu-memory-utilization
  max_seqs: 4                 # --max-num-seqs (default)
  reasoning_parser: qwen3     # optional
  tool_parser: hermes         # optional: --enable-auto-tool-choice --tool-call-parser
  lora:                       # optional: OpenAI model id -> adapter
    my-finetune:
      path: my-finetune       # relative to $LAB_MODELS/adapters, or LAB_ADAPTERS
      sha256: <sha256 of adapter_model.safetensors>
  max_lora_rank: 16
```

Each adapter is served beside the base under its own id, so the chat picks a fine-tune by name. An adapter's `sha256` is
part of the config hash, the way the weights' revision is, and the launch refuses an adapter whose bytes differ or whose
rank is above `max_lora_rank`. LoRA is on this path only; the Qwen3.8 launcher's DFlash2 path has not been tried with
adapters. `lab bench` still expects one served id, so it refuses a config with adapters.

### Changing the chat model

`lab promote <ref>` stops the old model, starts the new one, and tells the site. If the new one never gets healthy, the
old one comes back. The chat uses whatever model is hosted, and each old answer keeps the name of the model that wrote it.

To go back, `lab promote` the previous config. `lab unpublish <run>` removes published numbers.

## Speed

`lab bench <ref>` is `chat-c1-v1`: eight real chat prompts through the server's own OpenAI-compatible API, one at a
time, a discarded warmup and then a sampled and a greedy cohort, 1024 tokens each with thinking off. TTFT is the first
content delta; TPOT spreads first-to-last delta over the server's token count, never over chunks, because speculative
decoding packs several tokens into one. Every request must be cold, so each gets a fresh `cache_salt`.

The site shows these numbers on each model's page. A model whose thinking can't be turned off, such as Muse Glimmer 1.5,
can't take this test.

## The coding benchmark

**[Terminal-Bench](https://www.tbench.ai) 2.1**. A model gets a Linux container, a terminal
and a job to do, and the task's own tests decide whether it is solved. The site's
[methodology page](https://localinference.alexwoodka.com/methodology) explains the tasks, the rules
and when a lead counts.

```sh
lab/scripts/install-queue.sh tbench <commit> # first, and again after the lab changes: the queue runs from a fixed copy
cd lab
uv run lab tbench plan <name> <model>/<config> <model>/<config> --rounds 2
sudo systemctl start lab-tbench              # days of work; the lab goes into lab mode until it ends
uv run lab tbench status                     # where it stands, at any time
uv run lab tbench report                     # the ranking so far
uv run lab tbench finish                     # when it has ended: complete the run records
uv run lab publish <run> <run>
```

- **The tasks are pinned.** `lab/subsets/terminal-bench-2.1.json` holds 41 of the 89 tasks, each with its image's digest.
  They are the ones that ask for at most 15 minutes and 2 GB, less two that are broken.
- **The queue needs nobody there.** Every event goes to a log (`state/tbench/<plan>/events.jsonl`), and the log alone says
  what comes next. A crash, a reboot or a power cut costs the task that was running, which starts over.
- **A fault of this machine is never a model's result.** If the GPU, Docker, the internet or the model's server fails,
  the queue waits and runs the task again. `NOT_THE_MODELS` in `lab/src/lab/evals/harbor.py` is the list. One gap: an
  internet outage while a model is working isn't noticed.
- **Every model is asked the same way.** The agent talks to a proxy (`lab/src/lab/evals/proxy.py`) that drops its
  sampling settings, gives every answer the same cap of 32,768 tokens, and logs each request.
- **Only a fixed list of fields is published.** Commands, replies, transcripts and test output stay on the GPU host.

The host needs Docker, [Harbor](https://github.com/harbor-framework/harbor) in `~/tbench/harbor-venv`, and a checkout of
the tasks in `~/tbench`. `harbor.py` has the paths and versions.

## The reasoning benchmark

Epoch AI's **[Chess Puzzles](https://epoch.ai/benchmarks/chess-puzzles)**: 100 positions with one best move each, graded
by Epoch's own code. It runs in the same kind of queue as the coding benchmark, with the same rules for crashes.

```sh
git clone https://github.com/epoch-research/chess-puzzles-mirror ~/evals/chess-puzzles
cd ~/evals/chess-puzzles && git checkout 32a4269348e7bca5515753b4ceaaf2363cbc2ef7 && uv sync --frozen --no-dev
lab/scripts/install-queue.sh evals <commit>  # from the repository, first and again after the lab changes
cd lab
uv run lab evals plan chess-puzzles <name> <model>/<config> <model>/<config>
sudo systemctl start lab-evals
uv run lab evals status                      # then report, finish and publish as above
```

- **The puzzles stay out of this repository,** which has no license to copy them. The queue checks that the checkout is at
  the pinned commit, and that the grader passes every known answer and no wrong one, before each model.
- **A puzzle gets 48,000 tokens, over all replies.** Then the proxy lets one last request through, with 16,000 tokens and
  the least thinking the model allows, that has to name a move. Together they just fit a 65,536-token context, so nothing is summarised.
- **The first 10 puzzles of each model are a trial, and they count.** The queue ends there and gives chat back if a model
  can't be cut off and then name a move, if a puzzle has no result, if over half of a model's puzzles ran into the limit,
  or if the whole run would take over 48 hours. `lab evals reopen` accepts the trial as it is, and starting the service goes on.
- **`lab evals` and `lab tbench` are two queues.** Each has its own plans (`state/evals`, `state/tbench`), service and
  installed copy. They share the GPU lock, so one waits for the other.

A benchmark is a module that has the names in `lab/src/lab/evals/benches.py`.

The site's benchmarks are a list in `web/src/benchmarks.ts`. To add one whose runs carry graded attempts, add an entry
under the tier of its runs. The page then shows it, and with two or more it opens with a table of every model on every
benchmark.

An earlier LiveBench result keeps its page on the site. Nothing here can run LiveBench any more.

## Deploying your own

You need a **GPU host** (Linux, an NVIDIA card, [uv](https://docs.astral.sh/uv/), a checkout described under
[Engines](#engines)) and a **web host** with Docker, both on one [Tailscale](https://tailscale.com) tailnet, plus a
Cloudflare zone with a tunnel for the public side. The web host is expected to run a shared "edge": Caddy (with a
healthcheck) and cloudflared on a Docker network named `edge`, and a Caddyfile that defines a `secheaders` snippet.

On the **GPU host**, from a clone of this repository at `~/llm-lab` (the recovery unit expects it there):
```sh
cd ~/llm-lab/lab && uv sync
echo 'export HF_HOME=/path/to/a/big/disk/hf' >> ~/.bashrc     # models are large; LAB_MODELS moves the lab's own files
sudo loginctl enable-linger "$USER"                           # user units (lab-hosted, lab-recover) survive logout
mkdir -p ~/.config/systemd/user && cp systemd/lab-recover.* ~/.config/systemd/user/ && systemctl --user daemon-reload
systemctl --user enable --now lab-recover.timer               # chat comes back if a GPU job dies mid-run
sudo tailscale set --operator="$USER"                         # lets you run `tailscale serve`
tailscale serve --bg --https=8443 http://127.0.0.1:8080       # the hosted model, for the chat and the status probe
cp ../web/deploy/local.env.example ../web/deploy/local.env    # how push.sh reaches the web host; edit it
```
Cap the GPU's power at boot on the machine that owns the card, as root (`nvidia-smi -pm 1 && nvidia-smi -pl 300`,
for example from a oneshot unit), or set `LAB_MAX_POWER_W` to the limit you run: GPU work refuses to start above it.
`lab promote` writes the hosted model's user unit. Then put the site's publishing address and token in
`lab/settings.yaml` (gitignored, mode 600):
```yaml
web_url: https://web.<tailnet>.ts.net
ingest_token: "<INGEST_TOKEN from the app's .env on the web host>"
```

On the **web host**, as the user who will deploy (uid 1000, which the site's container runs as), pick an app
directory, say `/opt/llmlab`, and copy `web/deploy/env.example` to `/opt/llmlab/.env` (mode 600). Fill in every
line: the secret (`openssl rand -hex 32`), the public hostnames, the GPU host's tailnet name and address,
a data directory that user owns, and the edge Caddy's details; `env.example` explains each. Then:
```sh
sudo tailscale serve --bg --https=443 http://127.0.0.1:3000     # the publishing API, tailnet only
```
If the web host is a tagged tailnet node, member grants don't cover its outgoing traffic: grant it `tcp:8443` to the
GPU host.

In **Cloudflare Zero Trust**, in this order, so the chat is never reachable without Access:
1. Settings → Authentication: enable One-time PIN or an identity provider.
2. Access → Applications → Add → Self-hosted, for `CHAT_HOST` with an empty path, and a policy that allows only your
   own email. No Bypass, Service Auth or Everyone rules.
3. The tunnel's public hostnames: `SITE_HOST` → `http://caddy:80`, and `CHAT_HOST` → `http://caddy:80` with
   **Protect with Access** on.

Then deploy from the GPU host:
```sh
web/deploy/push.sh                                            # copy web/ to <app dir>/repo there and run deploy.sh
ssh -t <web host> <app dir>/repo/deploy/apply-caddy.sh        # first time, or after editing Caddyfile.llmlab
```
and add the watchdog to the web host's crontab:
```
*/10 * * * * <app dir>/repo/deploy/check-public.sh --chat-only >> <app dir>/logs/public-check.log 2>&1
```

- `push.sh` copies `web/` to `<app dir>/repo` on the web host (the previous tree stays in `repo.prev`) and runs `deploy.sh`.
- `deploy.sh` backs up the SQLite database, rebuilds, refuses to attach the chat to `edge` while it is published
  without Access, and stops the stack if anything but 127.0.0.1:3000 is published or any other llmlab container joins
  `edge`. It finishes with `check-public.sh`.
- `check-public.sh` runs every 10 minutes with `--chat-only`. If the chat stops redirecting to Cloudflare Access, it
  disconnects it from Caddy; if the public site answers on `/api` or leaks a tailnet address, it disconnects
  the site. `--dry-run` reports without changing anything.
- `apply-caddy.sh` renders `Caddyfile.llmlab` from `.env`, validates it in a throwaway Caddy, edits the shared
  Caddyfile in place (it's a single-file bind mount), restarts Caddy, checks the other sites and both hostnames, and
  restores the backup on any failure. `--check` only compares what Caddy would run with what it runs now.

Rollback: move `repo.prev` back to `repo`, so that the watchdog matches what runs, then run its `deploy/deploy.sh` and
`deploy/apply-caddy.sh`, which changes only this app's part of the Caddyfile. `repo.prev` is one deploy back; for an
older version, push that commit. Database backups are in `$LLMLAB_DATA_DIR/site/backups`. The chats, in
`$LLMLAB_DATA_DIR/chat`, have no backup, so a deleted chat is gone.

To switch the chat off at once, delete its public hostname in Cloudflare, or run
`docker network disconnect edge llmlab-chat-1`, which lasts until the next deploy.

## Development

```sh
cd lab && uv run pytest
sg docker -c "uv run pytest -m docker"     # minutes long: real Harbor trials in real containers, no model needed
cd web && npm test && npx tsc --noEmit
INGEST_TOKEN=devtoken npm run dev          # pages on http://127.0.0.1:3000, publishing API on http://127.0.0.1:3100
scripts/prepush-check.sh                   # before a push: your private literals (~/.config/llm-lab) in all history
```
To publish to a local dev site, set `web_url: http://127.0.0.1:3100` and `ingest_token: devtoken` in `lab/settings.yaml`.
`lab/tests/test_repo_hygiene.py` fails if a tracked file names a tailnet host or address, an inbox or a host's disk;
examples use `example-tailnet`, `100.64.0.1` and `example.com`.

## License

Apache License 2.0 ([LICENSE](LICENSE)). [NOTICE](NOTICE) lists the material this repository adapts (the chat
benchmark's prompts from syv-ai/qwen38-27b-rtx3090) and what it fetches at run time under its own terms (such as
vLLM).

The history was rewritten once, when the repository went public, to take one homelab's private details out of it;
[docs/history-rewrite.md](docs/history-rewrite.md) maps the old commit ids, which runs published before then record
as their lab version, to the new ones.
