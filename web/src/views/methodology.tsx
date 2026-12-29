import { num } from '../format.ts';
import type { Hardware } from '../queries.ts';

/**
 * "How it's measured". Keep in step with the lab code: lab/src/lab/bench/http_chat.py (chat benchmark),
 * lab/src/lab/telemetry.py (sampling, throttle bits), lab/src/lab/gpu/hosted.py (clean start),
 * lab/src/lab/catalog.py (config hash), lab/src/lab/evals (coding tasks, chess puzzles), web/src/scoring.ts (which leads are clear).
 */
export const Methodology = (props: Hardware) => (
  <article class="prose">
    <p class="crumb"><a href="/benchmarks">← Benchmarks</a></p>
    <h1>How it's measured</h1>
    <p class="lead">
      Every number on this site comes from a scripted run on one machine. This page explains what each run does, what the
      numbers mean, and what they don't cover.
    </p>

    <h2>The machine</h2>
    {props.hardware.length > 0 ? (
      <ul>
        {props.hardware.map((h) => (
          <li>
            {h.gpu_name} with {Math.round(h.gpu_vram_mb / 1024)} GB of VRAM at a {num(h.power_limit_w, 0)} W power limit (driver {h.driver},
            CUDA {h.cuda}); {h.cpu_model} with {h.cpu_threads_visible} threads; {Math.round(h.ram_mb / 1024)} GB of RAM.
          </li>
        ))}
        <li>The GPU runs at its stock 350 W power limit with no clock lock.</li>
        {props.builds.length > 0 && <li>Engine builds: {props.builds.map((b) => `${b.engine}@${b.commit_sha ?? '?'}`).join(', ')}.</li>}
      </ul>
    ) : (
      <p>Hardware details appear here once results are published.</p>
    )}

    <h2 id="terminal-bench">Coding: Terminal-Bench 2.1</h2>
    <p>
      <a href="https://www.tbench.ai">Terminal-Bench</a> gives a model a Linux container, a terminal and a job to do, such
      as fixing code, recovering data or setting up a server. The model works alone until it says it is done or runs out of
      time. Then the task's own tests decide whether it is solved.
    </p>
    <ul>
      <li>
        <strong>41 of the 89 tasks.</strong> These are the ones that ask for at most 15 minutes and 2 GB of memory, less
        two whose official solution or tests are broken. The longer and heavier tasks are left out, so this is an easier set than the full benchmark.
      </li>
      <li><strong>Two rounds.</strong> Every model tries every task twice, and all models finish a round before the next one starts.</li>
      <li>
        <strong>The same rules for every model:</strong> the benchmark's standard agent, Terminus 2, run by Harbor; one task
        at a time; one CPU core and 2 GB of memory in the container; and the task's own time limit.
      </li>
      <li><strong>Thinking at the highest setting.</strong> Each model runs at its "xhigh" level, with its maker's own sampling settings.</li>
      <li>One reply can hold up to 32,768 tokens, thinking included.</li>
      <li>
        <strong>Speed counts.</strong> The clock runs while a model thinks, so a faster setup gets more done in the same 15
        minutes. That is on purpose: it is what using the model on this card is like.
      </li>
      <li>
        <strong>What counts.</strong> A task is solved if its tests pass, even when the model ran out of time before it said
        it was done. Running out of memory, or breaking the container so that the tests can't run, is the model's own result. If this machine fails instead, for example because the model's server
        crashed, the task runs again.
      </li>
      <li>
        <strong>The tests themselves are checked.</strong> Every official solution passed three times before the first
        round, and once more after the last.
      </li>
    </ul>

    <h2 id="chess-puzzles">Reasoning: Chess Puzzles</h2>
    <p>
      <a href="https://epoch.ai/benchmarks/chess-puzzles">Chess Puzzles</a>, by Epoch AI, shows a model a chess position as a
      line of text. The model has to find the one best move, with no chess program and no board to look at.
    </p>
    <ul>
      <li><strong>All 100 puzzles, one try each,</strong> through Epoch's own code. A move counts only if it is the puzzle's solution. No AI judges anything.</li>
      <li>
        <strong>A model may think until its context window is full,</strong> less 4,000 tokens for the question and the
        answer. Then it must name its move at once, with everything it has thought so far. Epoch allows 1,000,000
        tokens, which could take weeks on this card.
      </li>
      <li>
        <strong>The windows differ, and that counts.</strong> Each model has the window of its setup on this card, which
        the benchmarks page lists under Settings. A model with a larger one can think for longer, so a lead can come from
        the window as well as from better reasoning. As with speed in the coding tasks, that is on purpose.
      </li>
      <li>
        <strong>Thinking at the highest setting,</strong> as for coding. Only the forced move gets the least thinking a model
        allows, as in Epoch's own runs. For the Qwen models that is none, and for Muse Glimmer a little.
      </li>
      <li>A wrong move, an impossible one or none at all is the model's own result. If the model's server crashed, the puzzle runs again.</li>
      <li>
        <strong>Published scores are from Epoch AI.</strong> They are there for scale, and are not ranked with the ones
        measured here, because of the different limit.
      </li>
    </ul>

    <h2>What the numbers mean</h2>
    <h3>Which leads count</h3>
    <ul>
      <li>Tasks solved is the average over the rounds, so a task solved in one round of two counts as a half.</li>
      <li>
        The leader clearly beats another model only if its lead is unlikely to come from the choice of tasks. The test redraws
        the tasks at random, with repeats, and asks how often the lead would disappear. With three models that must be less
        than 0.83% of the time. The limit gets lower with every model added, so that it stays at 95% for all the pairs together.
      </li>
      <li>
        Models are listed by score. The first one that the leader clearly beats is behind, and so is every model with the same
        score or a lower one. The ones above it are too close to call.
      </li>
      <li>This test, at 95% for three models, was fixed before the first coding run.</li>
      <li>The likely range on a model's page is the 95% interval of the same redraw for one model. Two ranges can overlap even when one model is clearly better, since both models face the same tasks.</li>
    </ul>

    <h3>Time, tokens and energy</h3>
    <ul>
      <li>All three are averages over every try, solved or not.</li>
      <li>
        <strong>Model running</strong> is the time the model took for its answers, reading the prompt included. <strong>Model
        waiting</strong> is the rest, mostly the commands it started. An answer that was cut off when the time ran out counts as waiting
        too, because its tokens were never reported.
      </li>
      <li><strong>Speed</strong> is the tokens written, thinking included, per second of model running.</li>
      <li><strong>Energy</strong> is what the GPU used during the whole try, waiting included.</li>
      <li>VRAM in the setup table is the highest reading of the run, from averages over five minutes.</li>
    </ul>

    <h3>What it can't tell you</h3>
    <ul>
      <li>Don't compare these numbers with public Terminal-Bench leaderboards. The tasks, time limits and hardware differ.</li>
      <li>Each result is for one compressed version of a model, on one server and one card, and not for the model in general.</li>
      <li>
        The coding tasks need the internet. An outage before a task or during grading is noticed and waited out. One while a model
        is working is not, and could cost it that task.
      </li>
      <li>The tasks and puzzles are public, so newer models may have seen them in training.</li>
    </ul>

    <h2 id="chat-benchmark">Chat benchmark</h2>
    <p>
      Coding tasks don't show how fast a chat reply feels, so that is measured separately, and shown on each model's page. Every config answers the same chat requests through its own HTTP API, the way a chat client talks to it.
    </p>
    <ul>
      <li><strong>Prompts:</strong> eight real chat prompts, each answered with up to 1,024 tokens, one request at a time, streamed.</li>
      <li>
        <strong>Warm before timing:</strong> the server boots, then answers all eight prompts once, and those answers are
        thrown away. vLLM compiles kernels the first time it boots, so nothing is timed until the server is warm.
      </li>
      <li>
        <strong>Two passes:</strong> default sampling (temperature 1.0, top-p 0.95, top-k 20, the same for every model)
        and greedy decoding (temperature 0). Pages lead with default sampling.
      </li>
      <li>
        <strong>Thinking off</strong>, so every request times the answer itself. The chat this machine hosts runs with
        thinking on.
      </li>
      <li><strong>Time to first token (TTFT):</strong> from sending the request to the first streamed token.</li>
      <li>
        <strong>Time per output token (TPOT)</strong> = (last content chunk − first content chunk) ÷ (completion tokens − 1).
        The token count comes from the server, never from counting chunks: speculative decoding sends several tokens in one
        chunk.
      </li>
      <li><strong>Decode speed</strong> = 1,000 ÷ mean TPOT in milliseconds. End-to-end speed also counts the wait for the first token.</li>
      <li>
        <strong>No cached prompts:</strong> each request gets its own cache salt. A run that reads anything from a prefix
        cache fails.
      </li>
      <li>
        <strong>Speculative decoding</strong> drafts several tokens ahead and checks them in one step. How many are accepted
        depends on the text, so other prompts can run faster or slower; the accepted-per-step column shows the average.
      </li>
      <li>
        <strong>VRAM:</strong> vLLM reserves its whole KV-cache pool when it starts, so its peak VRAM is what it
        preallocates, not what the requests used.
      </li>
      <li>The command line and settings the server actually ran with are recorded with each run, without local paths.</li>
      <li>Expect a few percent of variation between repeated runs, and up to about 5% for greedy decoding with speculation.</li>
    </ul>
    <p class="muted small">
      Protocol and prompts adapted from <a href="https://github.com/syv-ai/qwen38-27b-rtx3090">syv-ai/qwen38-27b-rtx3090</a> (Apache-2.0).
    </p>

    <h2>Every setting is explicit</h2>
    <p>
      Each config's exact launch command is on its model page. Settings that vLLM would otherwise pick for itself are
      always pinned: context length, KV-cache pool size, request slots, speculative decoding and prefix caching, with the
      serving scripts pinned to one commit.
    </p>
    <p>
      A benchmark run never chooses how a model samples. Those fields are stripped from every request, so what runs is what
      the config was launched with, and each run records it.
    </p>
    <p>Configs are hash-locked: changing any setting creates a new config instead of quietly rewriting published results.</p>

    <h2>A clean GPU for every run</h2>
    <p>
      Before a run starts, the lab takes an exclusive lock on the GPU, stops the chat model this machine hosts, and waits
      until less than 300 MiB of VRAM is in use. A chat benchmark also waits for the GPU to cool to 45 °C or below. A
      coding run doesn't, since it lasts for hours. The chat model restarts when the run ends, even if the run fails.
    </p>

    <h2>Power and efficiency</h2>
    <ul>
      <li>GPU telemetry (VRAM, power, temperature, utilization and throttle reasons) is read through NVIDIA's NVML, every 100 ms in a chat benchmark and every 10 seconds in the longer runs.</li>
      <li>
        Power and tokens per joule for each pass come from NVIDIA's cumulative energy counter over that pass. Only GPU power
        counts: CPU power isn't readable from inside the container.
      </li>
    </ul>

    <h2 id="livebench">Older test: LiveBench</h2>
    <p>
      Before Terminal-Bench, configs were scored on <a href="https://livebench.ai">LiveBench</a> v1, the 2024-11-25 release: 872 questions across data analysis,
      instruction following, math, reasoning and language. It didn't include
      coding. Those results stay on the model pages, and the benchmarks page leaves them out.
    </p>
    <ul>
      <li>Answers are graded locally by LiveBench's own scorers. Most questions score 0 or 1; some give partial credit.</li>
      <li>
        Each config is evaluated exactly as it serves chat, against its own server, thinking included where it has it.
      </li>
      <li>
        Every answer gets the same token cap, thinking included, whatever the config's speed. An answer cut off at the
        cap scores 0. Each model page shows the cap its run used.
      </li>
      <li>
        <strong>LiveBench lite</strong> is a fixed sample of 50 of those questions, 10 from each category, the same for
        every config. It runs in under an hour where the full set takes a day or more, so it gives a rough score: one
        question is worth 2 points, and the error bar is wide.
      </li>
      <li>Speed is measured separately, with the chat benchmark above.</li>
      <li>
        v1's questions are from 2024 and may be in newer models' training data. Compare setups of one model with each
        other rather than trusting the absolute scores.
      </li>
    </ul>

    <h2>Throttling</h2>
    <p>
      A run is flagged as throttled if the GPU reports hardware slowdown, thermal slowdown or a hardware power brake at any
      point. Running into the card's configured power limit is expected and doesn't count. Throttled runs stay visible and
      say so. A throttled chat benchmark never feeds the headline numbers. A benchmark run lasts for hours and can touch the
      thermal limit for a moment, so it still counts, and its page says how much of the run was affected.
    </p>

    <h2>Reproducibility</h2>
    <p>
      Every run records a hardware snapshot (GPU, driver, CUDA, power limit, CPU, RAM and kernel), the engine build (the
      vLLM or llama.cpp version, with the serving scripts' commit and patches), and the exact command. Each run has its own page with everything that was published, including the benchmark settings and a
      telemetry summary.
    </p>

    <h2>What these numbers don't show</h2>
    <ul>
      <li>They describe this one machine, not every RTX 3090.</li>
      <li>Speed runs measure one request at a time with eight real prompts. That is not multi-user serving throughput.</li>
      <li>Every benchmark run uses one sampling setup, its maker's own. Another setting might score differently.</li>
      <li>Models may have seen LiveBench v1's 2024 questions during training, which would flatter them.</li>
      <li>Output quality (perplexity, KL divergence) isn't measured yet.</li>
    </ul>
  </article>
);
