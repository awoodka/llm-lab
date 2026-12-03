# Plan: one benchmark, one engine, two modes

Updated 2026-12-03.

## Goal

The GPU host is used in two modes:

- **Hosting.** It serves a model to the private chat behind Cloudflare Access. The site, localinference.alexwoodka.com, shows that model and what it scores.
- **Lab.** The chat is off and the card is used for small-model and fine-tuning work. The site says the chat is off and why.

The lab compares models and serving setups **on this hardware**. The first question it should answer is what the
tuned vLLM stack buys over a plain quant of the same model:

- **Speed.** Measured with `chat-c1-v1`.
- **Quality.** Measured with one benchmark, LiveBench.

Every model runs on vLLM, configured for a single user.

## Decisions

| Decision | Why |
|----------|-----|
| The power ceiling defaults to 350 W, the 3090's stock limit. | The card is in a new machine whose supply carries the stock limit. |
| llama.cpp, llama-bench and the old benchmarks (AIME, GPQA, LiveCodeBench, BFCL) are removed. | Single engine and single benchmark. The site and the graphs get simpler. |
| LiveBench **v1** is the benchmark, run locally from the 2024-11-25 release. Agentic coding is left out. | v1's questions are public and graded automatically, and it runs against any OpenAI-compatible server. |
| LiveBench 2.0 is not used. | Its scored tasks are private. Only about 11 example and demo tasks are public, too few to separate setups. Its board scores come from LiveBench's own serving, not this card. Its agentic suites need Docker, which this host doesn't run. |
| Answers get a **fixed token cap**. It replaces the 5-minute thinking allowance that was scaled by speed. | Every setup gets the same thinking budget, so speed and quality are reported separately and compared fairly. |
| The cap is chosen once, by calibration. | One full run at the largest cap the context allows (about 60k tokens). A smaller cap's score is then computed by counting answers longer than that cap as cut off. The cap then stays fixed. |
| Runs published before the rework are unpublished. | They used benchmarks and allowances that no longer exist. Back up the site database first. |

## Steps

| # | Step | Status |
|---|------|--------|
| 1 | Rebuild hosting at 350 W on the new host | Done. `64k-dflash2` is promoted and answered a real chat request. `lab-recover.timer` is on and linger is enabled. |
| 2 | Remove llama.cpp and the old benchmarks | Done on `rework/integration`. Lab and web tests pass. |
| 3 | LiveBench v1 with a fixed cap | In progress. The driver, the grader environment, the fixed cap and the question pin are in place on `rework/integration`. Calibration and the comparison runs are not done. |
| 4 | A generic single-user vLLM launcher with LoRA support | Built on `rework/integration`, not run. A config without a `launcher` renders a plain `vllm serve` from the pinned venv: 4 slots by default, because Open WebUI sends background requests (titles, tags) beside the chat, and LoRA adapters served under their own ids. The comparison arms are catalog configs: `qwen3.8-27b-w4a16-autoround/64k-nospec` (the launcher's `SPEC=off`) and `qwen3.8-27b-w4a16-autoround/64k-dflash2`. |
| 5 | Lab mode | Built on `rework/integration`, tested with lab and web tests only. Not yet run on the host or deployed. `lab mode lab --reason <text>` turns chat off until `lab mode hosting`, through jobs, the recover timer and reboots. The site shows "Chat is off: <reason>" and never treats it as stale. README "Workflow" has the details. |

### Step 3 in order

1. Done. A LiveBench v1 driver in `lab/src/lab/evals/drivers/`, registered in `evals/registry.py` as `livebench`.
   It writes the lab's existing run format, one result per question with its category, length stop and token
   counts. Scores are fractions from 0 to 1, and a run publishes one score per category. `scripts/setup-livebench.sh`
   builds the grader's own venv. 872 questions, without coding, pinned in `lab/subsets/livebench.json`.
2. Done. A fixed cap in place of `evals/allowance.py`: `CAP_TOKENS` in `evals/cap.py`, 32,768 until calibration
   sets it. `lab eval` no longer needs a speed run.
3. Calibration. Run the full stack at the largest cap and record the measured wall time, which shows whether a
   full run per setup is practical or needs a fixed subset that keeps every category.
4. The comparison set, each with `lab bench` and `lab eval`:
   - Base W4A16 on the same launcher with speculative decoding off (`64k-nospec`, `SPEC=off`). "Base" is the
     prepared checkpoint: the launcher's prepare scripts already made its embeddings and output layer int8 so it
     fits in 24 GB, so this is not the plain published quant.
   - Base W4A16 with DFlash2.
   - The fast variant with DFlash2, which is the hosted config.
5. Site: score against decode speed, one point per setup. Then the methodology page and this README.

What the comparison should show:

- **DFlash2 is close to lossless.** It should move a setup right (faster) without moving it down. A score drop would
  mean something is broken.
- **The fast variant goes further than the base.** It adds an int4 output layer and drafter and a reduced draft
  vocabulary. LiveBench shows whether that costs quality.

## Risks

- **Contamination.** v1's questions date from 2024, and recent models have likely seen some of them, so absolute
  scores may be inflated by an unknown amount per model. Comparing setups of one model is less exposed, because every
  setup shares the same weights.
- **Run time.** A full thinking run may take a day or more per setup. That is a guess, and calibration measures it.
- **Memory.** The container has 20 GB of RAM, and one session was killed when it ran out (2026-12-03, 19.9 GB peak).
  Run long jobs detached. More RAM is needed before fine-tuning.

## Waiting on the operator

- Expose the hosted model to the tailnet:
  - `sudo tailscale set --operator=alex`
  - `tailscale serve --bg --https=8443 http://127.0.0.1:8080`
- SSH access from this host to the web host. Then `web_url` and `ingest_token` go in `lab/settings.yaml`. Both are
  needed to deploy the site and to unpublish the old runs.
