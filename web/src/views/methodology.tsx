import { num } from '../format.ts';

/**
 * "How it's measured". Keep in step with the lab code: lab/src/lab/bench/http_chat.py (chat benchmark),
 * lab/src/lab/telemetry.py (sampling, throttle bits), lab/src/lab/gpu/hosted.py (clean start),
 * lab/src/lab/catalog.py (config hash), lab/src/lab/evals/cap.py (answer cap), lab/src/lab/evals/drivers/livebench.py.
 */
export const Methodology = (props: { hardware: Record<string, any>[]; builds: Record<string, any>[] }) => (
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

    <h2 id="chat-benchmark">Chat benchmark</h2>
    <p>
      Every config answers the same chat requests through its own HTTP API, the way a chat client talks to it.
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
      A benchmark never chooses how a model samples: those fields are stripped from every request, so what runs is what
      the config was launched with. vLLM does not report that setting, so each run records it from the model's own
      generation config plus any override in the launch.
    </p>
    <p>Configs are hash-locked: changing any setting creates a new config instead of quietly rewriting published results.</p>

    <h2>A clean GPU for every run</h2>
    <p>
      Before a run starts, the lab takes an exclusive lock on the GPU, stops the chat model this machine hosts, and waits
      until less than 300 MiB of VRAM is in use and the GPU has cooled to 45 °C or below. The chat model restarts when the
      run ends, even if the run fails.
    </p>

    <h2>Power and efficiency</h2>
    <ul>
      <li>GPU telemetry (VRAM, power, temperature, utilization and throttle reasons) is sampled every 100 ms through NVIDIA's NVML.</li>
      <li>
        Power and tokens per joule for each pass come from NVIDIA's cumulative energy counter over that pass. Only GPU power
        counts: CPU power isn't readable from inside the container.
      </li>
    </ul>

    <h2>Quality: LiveBench</h2>
    <p>
      Speed alone doesn't say whether a model can do the work, so each config is also scored on{' '}
      <a href="https://livebench.ai">LiveBench</a> v1, the 2024-11-25 release: 872 questions across data analysis,
      instruction following, math, reasoning and language. Coding is left out for now.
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

    <h2>The score</h2>
    <ul>
      <li>A config's score is the mean of its benchmark results.</li>
      <li>The ± figure is one standard error, carried through from each benchmark's own error.</li>
      <li>Configs whose scores are within one combined standard error share a rank, shown as "=2".</li>
    </ul>

    <h2>Throttling</h2>
    <p>
      A run is flagged as throttled if the GPU reports hardware slowdown, thermal slowdown or a hardware power brake at any
      point. Running into the card's configured power limit is expected and doesn't count. Throttled runs stay visible with a
      tag. A throttled chat benchmark never feeds the headline numbers; a throttled LiveBench run still counts, since
      the answer cap doesn't depend on speed.
    </p>

    <h2>Reproducibility</h2>
    <p>
      Every run records a hardware snapshot (GPU, driver, CUDA, power limit, CPU, RAM and kernel), the engine build (the
      vLLM version with the serving scripts' commit and patches), and the exact command. Each run has its own page with everything that was published, including the benchmark settings and a
      telemetry summary.
    </p>

    <h2>What these numbers don't show</h2>
    <ul>
      <li>They describe this one machine, not every RTX 3090.</li>
      <li>Speed runs measure one request at a time with eight real prompts. That is not multi-user serving throughput.</li>
      <li>Every score carries a standard error; configs too close to call share a rank.</li>
      <li>Each config is benchmarked with one sampling setup, the one it serves chat with. Another setting might score differently.</li>
      <li>Models may have seen LiveBench v1's 2024 questions during training, which would flatter them.</li>
      <li>Output quality (perplexity, KL divergence) isn't measured yet.</li>
    </ul>
  </article>
);
