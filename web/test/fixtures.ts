import assert from 'node:assert/strict';
import { IngestBody } from '../src/contract.ts';
import type { Probe, ProbeFn } from '../src/status.ts';

export const TOKEN = 'test-token-0123456789abcdef0123456789abcdef';

type Overrides = {
  runId?: string;
  sha?: string;
  configHash?: string;
  configSlug?: string;
  ctx?: number;
  throttled?: boolean;
  startedAt?: string;
  /** Default-sampling and greedy decode t/s. */
  decode?: number;
  greedy?: number;
};

const GEMMA_BASE = { slug: 'gemma-3-4b-it', name: 'Gemma 3 4B IT', arch: 'dense', params_b: 3.88 };
const QWEN_BASE = { slug: 'qwen3.8-27b', name: 'Qwen3.8 27B', arch: 'dense', params_b: 27 };
export const MODEL = 'gemma-3-4b-it-w4a16';
export const QWEN_MODEL = 'qwen3.8-27b-w4a16-autoround-fast';

/** The chat benchmark's metrics, as lab/src/lab/bench/http_chat.py publishes them. */
function chatMetrics(decode: number, greedy: number, spec: boolean) {
  const cohort = (method: string, tps: number) =>
    [
      { key: 'decode_tps', value: tps, stddev: +(tps * 0.03).toFixed(2), n: 8, unit: 't/s', samples: Array(8).fill(tps) },
      { key: 'tpot_ms', value: +(1000 / tps).toFixed(3), unit: 'ms' },
      { key: 'ttft_ms', value: spec ? 169 : 212, unit: 'ms' },
      { key: 'prefill_tps', value: 1450, unit: 't/s' },
      { key: 'e2e_tps', value: +(tps * 0.97).toFixed(2), unit: 't/s' },
      { key: 'out_tokens_mean', value: 981, unit: 'tokens' },
      { key: 'gpu_w_avg', value: 245, unit: 'W' },
      { key: 'tokens_per_joule', value: +(tps / 245).toFixed(3), unit: 'tok/J' },
      ...(spec ? [{ key: 'spec_accept_len', value: 3.21, unit: 'tok/step' }] : []),
    ].map((m) => ({ ...m, method, n_prompt: 0, n_gen: 1024, depth: 0, concurrency: 1 }));
  const run = [
    { key: 'load_s', value: spec ? 72 : 9, unit: 's' },
    { key: 'vram_peak_mb', value: spec ? 23450 : 18740, unit: 'MiB' },
    { key: 'ram_peak_mb', value: 5120, unit: 'MiB' },
    { key: 'oom_kills', value: 0, unit: 'count' },
  ].map((m) => ({ ...m, method: 'http' }));
  return [...cohort('http-sampled', decode), ...cohort('http-greedy', greedy), ...run];
}

/** A minimal valid ingest bundle: one chat-benchmark run of a small gemma config; tests override the parts they vary. */
export function bundle(o: Overrides = {}) {
  const slug = o.configSlug ?? 'default';
  return IngestBody.parse({
    schema_version: 2,
    bundle_sha: o.sha ?? 'sha-1',
    base_model: GEMMA_BASE,
    model: { slug: MODEL, name: 'Gemma 3 4B IT W4A16', base: GEMMA_BASE.slug, engine: 'vllm', format: 'safetensors', quant: 'W4A16', file_size_bytes: 2483218432 },
    config: {
      slug, name: o.configSlug ?? 'Default', config_hash: o.configHash ?? 'hash-a', params: { launcher: 'single-user/start_qwen.sh', ctx: o.ctx ?? 8192 },
      launch_command: 'CTX=fast single-user/start_qwen.sh',
    },
    hardware: { gpu_name: 'RTX 3090', gpu_vram_mb: 24576, driver: '595.99.02', cuda: '13.2', power_limit_w: 280, pcie: 'Gen3 x16', cpu_model: 'Ryzen 5 3600', cpu_threads_visible: 6, ram_mb: 16384, kernel: '7.0', os: 'Debian 13' },
    engine_build: { engine: 'vllm', version: '0.28.0', commit_sha: 'bae2023ff', extra: { dirty: false } },
    run: {
      id: o.runId ?? '4f7c1f0e-8a3b-4c56-9d2e-0a1b2c3d4e5f', kind: 'speed', status: 'ok', started_at: o.startedAt ?? '2026-09-15T01:00:00Z',
      lab_version: '0.1.0', cli_args: `lab bench ${MODEL}/${slug}`, throttled: o.throttled ?? false, raw: { protocol: 'chat-c1-v1' },
    },
    metrics: chatMetrics(o.decode ?? 175.9, o.greedy ?? 177.2, false),
  });
}

/** Qwen3.8 27B with speculative decoding: a second base model, and telemetry for the power and VRAM charts. */
export function qwenBundle(o: Overrides = {}) {
  const slug = o.configSlug ?? '64k-dflash2';
  return IngestBody.parse({
    ...bundle(o),
    schema_version: 2,
    bundle_sha: o.sha ?? 'chat-qwen-1',
    base_model: QWEN_BASE,
    model: {
      slug: QWEN_MODEL, name: 'Qwen3.8 27B W4A16 AutoRound (fast)', base: QWEN_BASE.slug, engine: 'vllm', format: 'safetensors',
      quant: 'W4A16', file_size_bytes: 19470000000, source_repo: 'dbirks/Qwen3.8-27B-W4A16-AutoRound',
    },
    config: {
      slug, name: slug, config_hash: o.configHash ?? 'hash-qwen', params: { launcher: 'single-user/start_qwen.sh', ctx: 65536, spec: 'dflash2' },
      launch_command: 'SPEC=dflash2 CTX=fast PREFIX_CACHE=1 single-user/start_qwen.sh',
    },
    run: {
      id: o.runId ?? '8b8b8b8b-1111-4222-8333-444444444444', kind: 'speed', status: 'ok', started_at: o.startedAt ?? '2026-09-17T03:00:00Z',
      lab_version: '0.1.0', cli_args: `lab bench ${QWEN_MODEL}/${slug}`, throttled: o.throttled ?? false, raw: { protocol: 'chat-c1-v1' },
      telemetry: [0, 1, 2].map((t) => ({ t, power_w: 240, vram_mb: 23450, temp_c: 60, util: 99 })),
    },
    metrics: chatMetrics(o.decode ?? 124.4, o.greedy ?? 136.8, true),
  });
}

type EvalOverrides = {
  runId?: string;
  sha?: string;
  tier?: 'quick' | 'deep';
  startedAt?: string;
  throttled?: boolean;
  configHash?: string;
  configSlug?: string;
  /** Task key to fraction solved, e.g. { bench_a: 0.24 }. */
  scores?: Record<string, number>;
  /** Score the Qwen config instead of the gemma one. */
  qwen?: boolean;
};

const QUICK_SCORES = { bench_a: 0.24, bench_b: 0.46 };
const DEEP_SCORES = { bench_c: 0.1 };
const N_TASKS: Record<string, number> = { bench_a: 100, bench_b: 400, bench_c: 30 };

/** A v2 capability-evals bundle for the gemma config, quick tier by default. */
export function evalsBundle(overrides: EvalOverrides = {}) {
  const tier = overrides.tier ?? 'quick';
  const scores = overrides.scores ?? (tier === 'quick' ? QUICK_SCORES : DEEP_SCORES);
  const base = overrides.qwen
    ? qwenBundle({ configHash: overrides.configHash, configSlug: overrides.configSlug })
    : bundle({ configHash: overrides.configHash, configSlug: overrides.configSlug });
  return IngestBody.parse({
    ...base,
    schema_version: 2,
    bundle_sha: overrides.sha ?? `evals-${tier}-1`,
    run: {
      id: overrides.runId ?? (tier === 'quick' ? '11111111-2222-4333-8444-555555555555' : '66666666-7777-4888-8999-aaaaaaaaaaaa'),
      kind: 'evals',
      tier,
      status: 'ok',
      started_at: overrides.startedAt ?? '2026-09-16T02:00:00Z',
      lab_version: '0.1.0',
      cli_args: `lab eval ${base.model.slug}/${base.config.slug} --tier ${tier}`,
      throttled: overrides.throttled ?? false,
      raw: { cap: { cap_tokens: 32768, ctx: 65536 } },
    },
    metrics: Object.keys(scores).map((task) => ({
      key: 'eval_seconds_per_task', method: task, value: 42, unit: 's',
    })),
    eval_results: Object.entries(scores).map(([task, value]) => ({
      task,
      metric: 'accuracy',
      value,
      stderr: Math.sqrt((value * (1 - value)) / N_TASKS[task]),
      n_samples: N_TASKS[task],
      harness: 'lab',
      harness_version: '1.0.0',
      subset_id: `${task}-v1:abc123`,
      n_tasks: N_TASKS[task],
      attempts_per_task: task === 'bench_a' ? 4 : 1,
    })),
  });
}

/** A model-health probe that always reports the same state. */
export const probe = (value: Probe): ProbeFn => async () => value;

/**
 * Public pages name nothing private: no tailnet name or address (Tailscale's 100.64.0.0/10), no path on the lab's
 * hosts, and no email address.
 */
export function assertNoLeaks(html: string, where: string): void {
  assert.doesNotMatch(html, /ts\.net/, where);
  assert.doesNotMatch(html, /\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b/, where);
  assert.doesNotMatch(html, /(?<![\w.:/-])\/(home|mnt|srv|root)\//, where);
  assert.doesNotMatch(html, /[\w.+-]+@[\w-]+(\.[\w-]+)+/, where);
}

const CODERS = {
  a: { base: { slug: 'model-a', name: 'Model A', arch: 'dense' }, engine: 'llama.cpp' },
  b: { base: { slug: 'model-b', name: 'Model B', arch: 'moe' }, engine: 'vllm' },
  c: { base: { slug: 'model-c', name: 'Model C', arch: 'dense' }, engine: 'vllm' },
} as const;

/** A Terminal-Bench run: two rounds of 40 tasks, of which the model solves the ones `solves` says. The rest run out of time. */
export function codingBundle(who: keyof typeof CODERS, solves: (task: number, round: number) => boolean, o: { subset?: string; startedAt?: string; tasks?: number } = {}) {
  const { base, engine } = CODERS[who];
  const id = 'abc'.indexOf(who) + 1;
  const attempts = [1, 2].flatMap((round) => Array.from({ length: o.tasks ?? 40 }, (_, i) => {
    const passed = solves(i + 1, round);
    return {
      task: `task-${i + 1}`, category: i % 2 ? 'data-science' : 'security', difficulty: 'medium', round, passed, timed_out: !passed,
      work_s: passed ? 120 : 900, grade_s: 5, turns: 10, gpu_j: 36000, prompt_tokens: 1000, cached_tokens: 900,
      completion_tokens: 500, reasoning_tokens: 250, request_s: 10,
    };
  }));
  return IngestBody.parse({
    ...bundle(),
    schema_version: 3,
    bundle_sha: `coding-${who}`,
    base_model: base,
    model: { slug: base.slug, name: `${base.name} INT4`, base: base.slug, engine, format: 'gguf', quant: 'Q4_K' },
    config: { slug: 'fast', name: 'Fast', config_hash: `hash-coding-${who}`, params: { ctx: 65536 }, launch_command: 'run.sh' },
    run: {
      id: `0000000${id}-1111-4222-8333-444444444444`, kind: 'evals', tier: 'terminal-bench', status: 'ok', started_at: o.startedAt ?? '2026-12-25T08:00:00Z',
      duration_s: 36000, lab_version: '0.1.0', cli_args: 'lab tbench run', throttled: true, raw: { throttled_share: 0.004 },
      telemetry: [0, 120, 240].map((t) => ({ t, power_w: 300, temp_c: 60, vram_mb: 20000, util: 90 })),
    },
    metrics: [],
    eval_results: [{
      task: 'terminal-bench-2.1', metric: 'tasks solved', value: attempts.filter((a) => a.passed).length / attempts.length,
      harness: 'harbor', harness_version: '0.31.0', subset_id: o.subset ?? 'terminal-bench-2.1:abc', n_tasks: 40, attempts_per_task: 2,
    }],
    attempts,
  });
}
