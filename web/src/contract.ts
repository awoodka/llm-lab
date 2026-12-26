// The parts of lab/src/lab/schema.py's RunBundle that the site keeps; anything else in a bundle is dropped.
// Bump SCHEMA_VERSION on both sides together.
import { z } from 'zod';

export const SCHEMA_VERSION = 3;

/** The tier of a Terminal-Bench run. */
export const CODING_TIER = 'terminal-bench';

const num = z.number();
const optNum = z.number().nullable().default(null);
const optInt = z.number().int().nullable().default(null);
const optStr = z.string().nullable().default(null);

export const BaseModelInfo = z.object({
  slug: z.string(),
  name: z.string(),
  family: optStr,
  params_b: optNum,
  active_params_b: optNum,
  arch: z.enum(['dense', 'moe']),
  hf_repo: optStr,
});

export const ModelInfo = z.object({
  slug: z.string(),
  name: z.string(),
  engine: z.enum(['vllm', 'llama.cpp']),
  format: z.string(),
  quant: z.string(),
  bpw: optNum,
  file_size_bytes: optInt,
  source_repo: optStr,
  source_revision: optStr,
  notes: optStr,
});

export const ConfigInfo = z.object({
  slug: z.string(),
  name: z.string(),
  config_hash: z.string(),
  params: z.record(z.string(), z.unknown()),
  launch_command: z.string(),
  engine_files: z.record(z.string(), z.string()).default({}),
  notes: optStr,
});

export const HardwareSnapshot = z.object({
  gpu_name: z.string(),
  gpu_vram_mb: num,
  driver: z.string(),
  cuda: z.string(),
  power_limit_w: num,
  pcie: z.string(),
  cpu_model: z.string(),
  cpu_threads_visible: num,
  ram_mb: num,
  kernel: z.string(),
  os: z.string(),
});

export const EngineBuild = z.object({
  engine: z.string(),
  version: optStr,
  commit_sha: optStr,
  build_flags: optStr,
  extra: z.record(z.string(), z.unknown()).default({}),
});

export const Metric = z.object({
  key: z.string(),
  method: z.string(),
  n_prompt: z.number().int().default(0),
  n_gen: z.number().int().default(0),
  depth: z.number().int().default(0),
  concurrency: z.number().int().default(1),
  value: num,
  stddev: optNum,
  n: optInt,
  unit: z.string(),
  samples: z.array(num).nullable().default(null),
});

export const EvalResult = z.object({
  task: z.string(),
  metric: z.string(),
  /** Fraction (0-1); the site shows and scores it as a percentage. */
  value: num,
  stderr: optNum,
  n_samples: optInt,
  // which harness produced this, over which pinned subset
  harness: optStr,
  harness_version: optStr,
  subset_id: optStr,
  n_tasks: optInt,
  attempts_per_task: optInt,
});

/** One graded try at one Terminal-Bench task. */
export const TaskAttempt = z.object({
  task: z.string(),
  category: z.string(),
  difficulty: z.string(),
  round: z.number().int().positive(),
  passed: z.boolean(),
  timed_out: z.boolean(),
  /** An exception's class name, when something other than time ended the try. */
  error: optStr,
  work_s: num,
  grade_s: num,
  turns: optInt,
  summaries: optInt,
  gpu_j: optNum,
  prompt_tokens: z.number().int(),
  cached_tokens: optInt,
  completion_tokens: z.number().int(),
  reasoning_tokens: optInt,
  request_s: num,
  cap_hits: z.number().int().default(0),
});

export const RunRecord = z.object({
  id: z.string().uuid(),
  kind: z.enum(['speed', 'evals']),
  tier: optStr,
  status: z.literal('ok'),
  started_at: z.string(),
  duration_s: optNum,
  lab_version: z.string(),
  cli_args: z.string(),
  throttled: z.boolean(),
  notes: optStr,
  telemetry: z.array(z.record(z.string(), num)).default([]),
  raw: z.record(z.string(), z.unknown()).default({}),
});

export const IngestBody = z.object({
  /** Older lab versions still publish: v1 speed runs, v2 LiveBench runs. Terminal-Bench is v3 (see the refinement below). */
  schema_version: z.literal([1, 2, SCHEMA_VERSION]),
  bundle_sha: z.string(),
  base_model: BaseModelInfo,
  model: ModelInfo,
  config: ConfigInfo,
  hardware: HardwareSnapshot,
  engine_build: EngineBuild,
  run: RunRecord,
  metrics: z.array(Metric),
  eval_results: z.array(EvalResult).default([]),
  attempts: z.array(TaskAttempt).default([]),
}).superRefine((b, ctx) => {
  if (b.run.kind !== 'evals') return;
  if (b.schema_version < 2) {
    ctx.addIssue({ code: 'custom', path: ['schema_version'], message: 'evals runs require schema_version 2' });
  }
  if (!['quick', 'deep', CODING_TIER].includes(b.run.tier ?? '')) {
    ctx.addIssue({ code: 'custom', path: ['run', 'tier'], message: `evals runs need tier 'quick', 'deep' or '${CODING_TIER}'` });
  }
  if ((b.run.tier === CODING_TIER) !== b.attempts.length > 0) {
    ctx.addIssue({ code: 'custom', path: ['attempts'], message: `a '${CODING_TIER}' run carries its attempts, and no other run does` });
  }
});

export type IngestBody = z.infer<typeof IngestBody>;

/** `<model>/<config>`, as the lab names a config. */
const Ref = z.string().max(200).regex(/^[\w.-]+\/[\w.-]+$/);

/** Mirror of lab/src/lab/publish.py put_hosted(). The config needn't be published: the site names the model. */
export const HostedBody = z.object({ ref: Ref });

/** Mirror of lab/src/lab/publish.py put_pause(): benchmarks, evals and `lab serve` pause the hosted model;
 * `starting` reports a model that is loading (vLLM takes minutes to boot); `lab` is `lab mode lab`, with the
 * operator's reason as `note`. */
export const PauseBody = z.object({
  paused: z.boolean(),
  reason: z.enum(['bench', 'serve', 'evals', 'starting', 'lab']).nullable(),
  ref: Ref.nullable(),
  /** Same limit as MODE_REASON_MAX in lab/src/lab/cli.py. */
  note: z.string().trim().min(1).max(80).nullable().default(null),
});
