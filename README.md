# llm-lab

Benchmark local LLMs on one GPU, score what they can actually do, and publish the results to a read-only showcase
site. It runs **[Local Inference](https://localinference.alexwoodka.com)**: one RTX 3090 at its stock 350 W, that also
hosts a private chat, with every setting behind every number on the page.

- `lab/`: a Python CLI (`lab`) for the GPU host. It keeps the model and config catalog, runs speed benchmarks and
  capability evals, owns the GPU lock and the hosted chat model, and publishes runs.
- `web/`: the site, Node/TypeScript (Hono + SQLite), for a separate web host, with its deploy scripts in
  `web/deploy/`. It has two listeners: public pages, and a publishing API that only the tailnet can reach.

A **model** is a base model plus a quant (two quants of Qwen3.8 27B are different models). A **config** is one set
of runtime settings for a model (context, KV-cache pool, speculative decoding and so on), referenced as
`<model>/<config>`. A **run** is one benchmark or eval sitting; it stays local until you publish it.

## Current work: what the vLLM stack buys on this card

The lab is being reworked around one engine and one benchmark. Every model runs on vLLM, set up for a single user,
and quality is measured with LiveBench v1, which runs locally against the model's own server. The first comparison is
a plain W4A16 quant of Qwen3.8 27B, then the same quant with DFlash2, then the hosted fast variant: speed from
`lab bench`, quality from `lab eval`, plotted against each other. [docs/plan.md](docs/plan.md) has the decisions,
the steps and their status.

LiveBench is registered as `lab eval`'s one benchmark, with its grader and a fixed answer cap in place. The
calibration run that sets the cap and the comparison runs haven't been done yet. The earlier thinking-levers work
lives on in the [fork](https://github.com/awoodka/qwen38-27b-rtx3090) and in `lab runs thinking` and `lab runs markers`.

## Workflow

```sh
cd lab
uv run lab doctor

# create settings to try, copied from an existing config; keys without a prefix go to params
uv run lab config new qwen3.8-27b-w4a16-autoround-fast 32k --from 64k-dflash2 --set ctx=32768
uv run lab config show qwen3.8-27b-w4a16-autoround-fast/32k --cmd

# tinker interactively (pauses the hosted model; Ctrl-C resumes it)
uv run lab serve qwen3.8-27b-w4a16-autoround-fast/32k --host 0.0.0.0

# benchmark and score → inspect → publish
uv run lab bench qwen3.8-27b-w4a16-autoround-fast/32k
uv run lab eval qwen3.8-27b-w4a16-autoround-fast/32k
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
- `lab bench`, `lab eval` and `lab serve` still work; they leave chat off when they finish.
- Run your own GPU work under `state/gpu.lock`, through `lab gpu run --label <name> -- <command>` (it also checks the
  power cap and waits for empty VRAM) or `flock -n lab/state/gpu.lock <command>`. The lock is what keeps a lab job
  and your script off the card at once, and `lab mode hosting` refuses while it is held, because the chat unit can't
  start until the lock is free.

Guarantees:
- Every knob is rendered explicitly as a launcher variable, so engine defaults never leak into results.
- Configs are hash-locked: the site refuses a config slug that is republished with different settings.
- GPU jobs take `state/gpu.lock`, stop the hosted model, wait for idle VRAM and a GPU below 45 °C, then restart the hosted model afterwards, even after a crash: `lab-recover.timer` puts chat back within two minutes. In lab mode they leave it off.
- Lab mode persists in `state/mode.json` until `lab mode hosting`, and both `lab mode` commands converge when repeated.
- GPU work refuses to start while the card's enforced power limit is above `LAB_MAX_POWER_W` (350 W by default, the 3090's stock limit).
- A tier that runs for hours survives the terminal that started it: `lab eval` treats a dropped connection like Ctrl-C, saving its checkpoint and handing chat back, and resumes with `--resume`.
- While a benchmark or `lab serve` has the GPU, the homepage shows the chat as paused and names the model. The report is best effort and never slows a benchmark: the site probes the model's health itself.
- Published data names files, never paths or tailnet addresses: `lab publish` refuses a bundle that contains one.
- Nothing public can write. The site's pages and its publishing API are separate listeners, and only the pages are reachable through Caddy.

## How it's wired

```
visitor → Cloudflare (Access on the chat hostname only) → cloudflared → Caddy on the web host's `edge` Docker network
            SITE_HOST → llmlab-site:3000        pages only
            CHAT_HOST → llmlab-open-webui:8080  Caddy also requires the Access JWT header
GPU host → https://web.<tailnet>.ts.net (tailscale serve) → 127.0.0.1:3000 → site API listener (:3100)   lab publish / promote / pause
web host → https://<gpu-host>.<tailnet>.ts.net:8443 (tailscale serve) → the hosted model's server       chat, status probe
```

The chat is [Open WebUI](https://github.com/open-webui/open-webui) with no login of its own: Cloudflare Access is the
gate, Caddy refuses requests without Access's header, and `check-public.sh` cuts Open WebUI off from Caddy if the chat
ever stops redirecting to Access. The tailnet is plumbing only; nothing public points into it.

## Engine

The engine is vLLM, through a **pinned clone of
[syv-ai/qwen38-27b-rtx3090](https://github.com/syv-ai/qwen38-27b-rtx3090)**: patched vLLM 0.28.0 with a W4A16
AutoRound checkpoint and a DFlash2 draft model, which serves Qwen3.8 27B at 146 t/s of chat generation. Its fork,
**[awoodka/qwen38-27b-rtx3090](https://github.com/awoodka/qwen38-27b-rtx3090)**, adds opt-in levers that steer how
Qwen3.8 spends its thinking.

```
~/qwen-serving -> ~/qwen-serving-bae2023      the pin; an upgrade is a NEW clone, venv and config slug, then a symlink flip
  venv/                                       its own uv venv (Python 3.12); the GPU host itself stays free of torch
  single-user/start_qwen.sh                   the Qwen3.8 launcher; the lab sets every knob as an env var
  models/ -> <models disk>/qwen-serving/models  the W4A16 weights and the DFlash2 draft
~/qwen-serving-<sha7>                         another pinned commit's own clone and venv, e.g. the fork
```

- A config pins `launcher_commit`. `lab doctor` checks the pin, the patch series, the weights, the draft and the CUDA
  toolkit; a checkout that has drifted, or that grew an `api_key.txt`, refuses to start.
- The pin also picks the checkout: `~/qwen-serving-<sha7>` when it exists and isn't what `~/qwen-serving` already
  points at, else `~/qwen-serving`, so the hosted config's command line never changes. `LAB_QWEN_SERVING` pins one
  checkout for everything. A run records its checkout's GitHub origin as `launcher_repo`, so a fork's runs say so,
  and `lab doctor` checks every pinned checkout.
- The launcher binds `0.0.0.0` by default, so the lab always passes `HOST`. It never sends an API key.
- `CUDA_HOME` is part of the launch environment: flashinfer JIT-compiles kernels on a config's first boot, and through
  the `/usr/bin/nvcc` symlink it would look for CUDA headers in `/usr` and fail. Override with `LAB_CUDA_HOME`.
- The first boot of a config compiles for a few minutes; later boots take about a minute. Never wipe
  `~/.cache/vllm/torch_compile_cache` or `~/.cache/flashinfer` — an env change already recompiles what it must.
- VRAM is preallocated (`gpu_util`, a fixed KV pool), so the card must be empty before boot. `lab gpu run` takes the
  lock, pauses chat, runs a command in its own process group and restores chat afterwards.

### Any model: plain `vllm serve`

A config without a `launcher` is a plain `vllm serve` that the lab renders itself. It runs the `vllm` of the pinned
checkout's venv (`launcher_commit` picks the checkout, as above), so every model shares one patched vLLM. Every flag
is rendered from the config, so vLLM's defaults never leak in. The single-user defaults are 4 slots, because Open
WebUI sends title and tag requests beside the chat, and prefix caching on. `ctx` and `gpu_util` have no default.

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

`lab config show <ref> --cmd` prints the command. Each adapter is served beside the base under its own id, so the chat
picks a fine-tune by name. An adapter's `sha256` is part of the config hash, the way the weights' revision is, and the
launch refuses an adapter whose bytes differ or whose rank is above `max_lora_rank`. LoRA is on this path only; the
Qwen3.8 launcher's DFlash2 path has not been tried with adapters. `lab bench` still expects one served id, so it
refuses a config with adapters.

```sh
uv run lab bench qwen3.8-27b-w4a16-autoround-fast/64k-dflash2
uv run lab promote qwen3.8-27b-w4a16-autoround-fast/64k-dflash2    # rolls back on its own if it never gets healthy
```

Then set the default model in Open WebUI (Admin → Settings → Models) so new chats use it.

**Rollback:** `lab promote` the previous config and reset Open WebUI's
default model; for the serving stack itself, point `~/qwen-serving` back at the previous clone; `lab unpublish <run>`
removes published numbers.

## Speed

`lab bench <ref>` is `chat-c1-v1`: eight real chat prompts through the server's own OpenAI-compatible API, one at a
time, a discarded warmup and then a sampled and a greedy cohort, 1024 tokens each with thinking off. TTFT is the first
content delta; TPOT spreads first-to-last delta over the server's token count, never over chunks, because speculative
decoding packs several tokens into one. Every request must be cold, so each gets a fresh `cache_salt`.

## Capability evals

```sh
scripts/setup-livebench.sh                                          # once: LiveBench's grader venv and questions
uv run lab eval <ref>
uv run lab eval <ref> --limit 2                                     # a smoke test; never publishable
uv run lab eval <ref> --resume <run> --stop-at 07:30                # a run can span several sittings
```

The benchmark is **LiveBench v1**, its 2024-11-25 release: 872 questions in five categories (data analysis 150,
instruction following 200, language 140, math 232, reasoning 150), asked of the config's own server and graded by
LiveBench's own scorers.

- **Coding is left out.** Its grader runs the model's code, and the lab no longer has a sandbox to run it in.
- **The grader lives apart.** `scripts/setup-livebench.sh` clones LiveBench at a pinned commit into
  `~/livebench-v1` (`LAB_LIVEBENCH` moves it), gives it its own venv, and exports the release's questions to
  `<models dir>/datasets/`, downloading through a Hugging Face cache under the models dir (`HF_HOME` if set). Its
  dependencies (litellm, spaCy and more) never enter the lab's venv: the driver
  (`lab/src/lab/evals/drivers/livebench.py`) talks to one long-lived `livebench_bridge.py` process in that venv,
  one answer per line.
- **Scores are LiveBench's, from 0 to 1.** Most tasks score 0 or 1; table reformatting, plot unscrambling, the
  olympiad proofs and instruction following give partial credit. A run publishes the overall mean and one
  `eval_score_<category>` per category.
- **One deviation from LiveBench's own grading.** Where sympy can't decide a math (AMPS Hard) answer, LiveBench asks
  gpt-5-mini. The lab gives it no OpenAI key, so those answers score 0 and count in `eval_grader_errors`. Graded
  against their own ground truth, 96 of the 100 AMPS Hard questions score 1 without the tiebreaker.
- **The question list is pinned.** `lab/subsets/livebench.json` holds the question ids (`lab eval-pin livebench`
  writes it), and a run refuses a question set that has drifted from it.
- **Every answer gets the same cap.** `CAP_TOKENS` in `lab/src/lab/evals/cap.py`, thinking included, or the context
  the prompt leaves if that is less. A run records it under `raw.cap`. An answer that hits the cap
  (`finish_reason == "length"`) scores 0. It is 32,768 until the calibration run in [docs/plan.md](docs/plan.md)
  sets it, so eval needs no speed run first.
- Each config is scored exactly as it serves chat, thinking included, against its own server.
- The proxy (`lab/src/lab/evals/proxy.py`) is the only place request size is set. It counts every prompt with the
  server's own tokenizer and checks each answer against the server's usage.
- A run is published whole. `lab publish` refuses partial runs and `--limit` smoke tests.

### How a run spent its thinking

```sh
uv run lab runs thinking <run> [<run>...] [--baseline <run>] [--format table|markdown|csv]
uv run lab runs markers <run> --benchmarks <key>
```

`thinking` gives, per benchmark: accuracy ± SE, reasoning tokens (the server's count where the run kept it, else the
completion tokens, labelled), length stops, reflection-marker rates per 1,000 reasoning words and tok/s. With `--baseline` it adds task-paired deltas with bootstrap 95%
intervals and the net count of newly failed attempts. `markers` lists the words the reasoning opens its sentences with,
finished and cut-off attempts apart; it is where a marker penalty's word list comes from. Both print aggregates and task
ids only.

## Deploying your own

You need a **GPU host** (Linux, an NVIDIA card, [uv](https://docs.astral.sh/uv/), the vLLM checkout described under
[Engine](#engine)) and a **web host** with Docker, both on one [Tailscale](https://tailscale.com) tailnet, plus a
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
line: the two secrets (`openssl rand -hex 32` each), the public hostnames, the GPU host's tailnet name and address,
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
- `deploy.sh` backs up the SQLite database, refuses to attach Open WebUI to `edge` while the chat is published without
  Access, rebuilds, and stops the stack if anything but 127.0.0.1:3000 is published or any other llmlab container joins
  `edge`. It finishes with `check-public.sh`.
- `check-public.sh` runs every 10 minutes with `--chat-only`. If the chat stops redirecting to Cloudflare Access, it
  disconnects Open WebUI from Caddy; if the public site answers on `/api` or leaks a tailnet address, it disconnects
  the site. `--dry-run` reports without changing anything.
- `apply-caddy.sh` renders `Caddyfile.llmlab` from `.env`, validates it in a throwaway Caddy, edits the shared
  Caddyfile in place (it's a single-file bind mount), restarts Caddy, checks the other sites and both hostnames, and
  restores the backup on any failure. `--check` only compares what Caddy would run with what it runs now.

Rollback: redeploy `repo.prev`; restore a Caddyfile backup (`$EDGE_CADDYFILE.bak-*`) with `cat backup > "$EDGE_CADDYFILE"`
and `docker restart "$EDGE_CADDY_CONTAINER"`; database backups are in `$LLMLAB_DATA_DIR/site/backups`. To switch the
chat off at once, delete its public hostname in Cloudflare or run `docker network disconnect edge llmlab-open-webui-1`.

## Development

```sh
cd lab && uv run pytest
cd web && npm test && npx tsc --noEmit
INGEST_TOKEN=devtoken npm run dev          # pages on http://127.0.0.1:3000, publishing API on http://127.0.0.1:3100
scripts/prepush-check.sh                   # before a push: your private literals (~/.config/llm-lab) in all history
```
To publish to a local dev site, set `web_url: http://127.0.0.1:3100` and `ingest_token: devtoken` in `lab/settings.yaml`.
`lab/tests/test_repo_hygiene.py` fails if a tracked file names a tailnet host or address, an inbox or a host's disk;
examples use `example-tailnet`, `100.64.0.1` and `example.com`.

## License

Apache License 2.0 ([LICENSE](LICENSE)). [NOTICE](NOTICE) lists the material this repository adapts (the chat
benchmark's prompts from syv-ai/qwen38-27b-rtx3090) and what it fetches at run time under its own terms (vLLM and
Open WebUI).

The history was rewritten once, when the repository went public, to take one homelab's private details out of it;
[docs/history-rewrite.md](docs/history-rewrite.md) maps the old commit ids, which runs published before then record
as their lab version, to the new ones.
