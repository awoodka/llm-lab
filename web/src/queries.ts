import type { z } from 'zod';
import { BENCHMARKS } from './benchmarks.ts';
import { TaskAttempt } from './contract.ts';
import type { Db } from './db.ts';
import type { HostedRow, PauseRow } from './status.ts';

type Row = Record<string, any>;

export type MetricRow = {
  key: string;
  method: string;
  n_prompt: number;
  n_gen: number;
  depth: number;
  value: number;
  stddev: number | null;
  n: number | null;
  unit: string;
};

export type EvalRow = {
  task: string;
  metric: string;
  value: number;
  stderr: number | null;
  harness: string | null;
  harness_version: string | null;
  subset_id: string | null;
  n_tasks: number | null;
  attempts_per_task: number | null;
};

export type Attempt = z.infer<typeof TaskAttempt>;

const ATTEMPT_COLUMNS = Object.keys(TaskAttempt.shape) as (keyof Attempt)[];

export type Run = {
  id: string;
  kind: 'speed' | 'evals';
  tier: string | null;
  started_at: string;
  duration_s: number | null;
  throttled: boolean;
  cli_args: string | null;
  lab_version: string | null;
  engine: string;
  engine_version: string | null;
  commit_sha: string | null;
  /** The GitHub project, `owner/name`, and commit whose script starts the model. */
  launcher_repo: string | null;
  launcher_commit: string | null;
  driver: string;
  gpu_vram_mb: number;
  config_slug: string;
  config_name: string;
  model_slug: string;
  model_name: string;
  metrics: MetricRow[];
  evals: EvalRow[];
  /** Benchmark runs only: every graded try, in the order they ran. */
  attempts: Attempt[];
  telemetry: Record<string, number>[];
  raw: Row;
};

export type ConfigView = {
  id: number;
  slug: string;
  name: string;
  params: Record<string, unknown>;
  launch_command: string;
  notes: string | null;
  /** The chat benchmark over HTTP. */
  chat: Run | null;
  /** The quick run, then the deep one, of those there are. */
  liveBench: Run[];
  /** The latest run of each benchmark, of those there are. */
  benchmarks: Run[];
};

export type ModelView = {
  id: number;
  slug: string;
  name: string;
  engine: string;
  format: string;
  quant: string;
  file_size_bytes: number | null;
  source_repo: string | null;
  source_revision: string | null;
  notes: string | null;
  base: { slug: string; name: string; params_b: number | null; active_params_b: number | null; arch: string };
  configs: ConfigView[];
};

const RUN_SQL = `
  SELECT r.id, r.kind, r.tier, r.started_at, r.duration_s, r.throttled, r.cli_args, r.lab_version, r.telemetry_json, r.raw_json,
         e.engine, e.version AS engine_version, e.commit_sha, h.driver, h.gpu_vram_mb,
         e.extra_json ->> 'launcher_repo' AS launcher_repo, e.extra_json ->> 'launcher_commit' AS launcher_commit,
         c.slug AS config_slug, c.name AS config_name, m.slug AS model_slug, m.name AS model_name
  FROM runs r
  JOIN engine_builds e ON e.id = r.engine_build_id
  JOIN hardware_snapshots h ON h.id = r.hardware_id
  JOIN configs c ON c.id = r.config_id
  JOIN models m ON m.id = c.model_id`;

function toRun(db: Db, { telemetry_json, raw_json, ...r }: Row): Run {
  const attempts = db.prepare(`SELECT ${ATTEMPT_COLUMNS.join(', ')} FROM attempts WHERE run_id = ? ORDER BY round, rowid`).all(r.id);
  return {
    ...r,
    throttled: !!r.throttled,
    metrics: db.prepare('SELECT key, method, n_prompt, n_gen, depth, value, stddev, n, unit FROM metrics WHERE run_id = ? ORDER BY key, depth, n_prompt, n_gen').all(r.id),
    evals: db.prepare('SELECT task, metric, value, stderr, harness, harness_version, subset_id, n_tasks, attempts_per_task FROM eval_results WHERE run_id = ? ORDER BY task, metric').all(r.id),
    attempts: attempts.map((a) => ({ ...a, passed: !!a.passed, timed_out: !!a.timed_out })),
    telemetry: JSON.parse(telemetry_json),
    raw: JSON.parse(raw_json),
  } as Run;
}

/** Latest run of a kind and tier. Throttling skews a speed run, so an unthrottled one goes first there; the others count either way. */
function latestRun(db: Db, configId: number, kind: Run['kind'], tier: string | null): Run | null {
  const order = kind === 'speed' ? 'r.throttled, r.started_at DESC' : 'r.started_at DESC';
  const r = db
    .prepare(`${RUN_SQL} WHERE r.config_id = ? AND r.kind = ? AND r.tier IS ? ORDER BY ${order} LIMIT 1`)
    .get(configId, kind, tier);
  return r ? toRun(db, r) : null;
}

function toModel(db: Db, { base_slug, base_name, params_b, active_params_b, arch, ...m }: Row): ModelView {
  const configs = db.prepare('SELECT id, slug, name, params_json, launch_command, notes FROM configs WHERE model_id = ? ORDER BY created_at, id').all(m.id) as Row[];
  return {
    ...m,
    base: { slug: base_slug, name: base_name, params_b, active_params_b, arch },
    configs: configs.map(({ params_json, ...c }) => ({
      ...c,
      params: JSON.parse(params_json),
      chat: latestRun(db, c.id, 'speed', null),
      liveBench: ['quick', 'deep'].flatMap((tier) => latestRun(db, c.id, 'evals', tier) ?? []),
      benchmarks: [...BENCHMARKS.keys()].flatMap((tier) => latestRun(db, c.id, 'evals', tier) ?? []),
    })),
  } as ModelView;
}

const MODEL_SQL = `
  SELECT m.id, m.slug, m.name, m.engine, m.format, m.quant, m.file_size_bytes, m.source_repo, m.source_revision, m.notes,
         b.slug AS base_slug, b.name AS base_name, b.params_b, b.active_params_b, b.arch
  FROM models m JOIN base_models b ON b.id = m.base_model_id`;

/** Every model with a published run. */
export function getModels(db: Db): ModelView[] {
  return db.prepare(`${MODEL_SQL} WHERE EXISTS (SELECT 1 FROM configs c JOIN runs r ON r.config_id = c.id WHERE c.model_id = m.id) ORDER BY b.name, m.name`)
    .all().map((m) => toModel(db, m));
}

export function getModel(db: Db, slug: string): ModelView | null {
  const m = db.prepare(`${MODEL_SQL} WHERE m.slug = ?`).get(slug);
  return m ? toModel(db, m) : null;
}

export function getRun(db: Db, id: string): Run | null {
  const r = db.prepare(`${RUN_SQL} WHERE r.id = ?`).get(id);
  return r ? toRun(db, r) : null;
}

/** Every run of a config, newest first. */
export function getHistory(db: Db, configId: number): Run[] {
  return db.prepare(`${RUN_SQL} WHERE r.config_id = ? ORDER BY r.started_at DESC`).all(configId).map((r) => toRun(db, r));
}

/** Joins the model that a `<model>/<config>` ref names. */
const ofRef = (table: string) => `m.slug = substr(${table}.ref, 1, instr(${table}.ref, '/') - 1)`;

export function getHosted(db: Db) {
  return (db.prepare(`SELECT m.slug AS model_slug, m.name AS model_name FROM hosted h JOIN models m ON ${ofRef('h')} WHERE h.id = 1`).get() as HostedRow | undefined) ?? null;
}

/** Latest pause report from `lab` (benchmarks and `lab serve` pause the hosted model), with the model's name if published. */
export function getPause(db: Db) {
  return (db.prepare(
    `SELECT p.paused, p.reason, p.ref, p.note, p.since, m.slug AS model_slug, m.name AS model_name
     FROM hosted_pause p LEFT JOIN models m ON ${ofRef('p')} WHERE p.id = 1`,
  ).get() as PauseRow | undefined) ?? null;
}

/** Each distinct machine and engine build with a published run. */
export type Hardware = { hardware: Row[]; builds: Row[] };

export function getHardware(db: Db): Hardware {
  return {
    hardware: db.prepare('SELECT DISTINCT gpu_name, gpu_vram_mb, driver, cuda, power_limit_w, cpu_model, cpu_threads_visible, ram_mb FROM hardware_snapshots h WHERE EXISTS (SELECT 1 FROM runs r WHERE r.hardware_id = h.id)').all(),
    builds: db.prepare('SELECT DISTINCT engine, commit_sha FROM engine_builds e WHERE EXISTS (SELECT 1 FROM runs r WHERE r.engine_build_id = e.id) ORDER BY engine').all(),
  };
}

// -- chat benchmark ----------------------------------------------------------
export function pick(run: Run | null, key: string, method: string): MetricRow | undefined {
  return run?.metrics.find((m) => m.key === key && m.method === method);
}

/** The chat benchmark's cohorts: the model's default sampling (what pages lead with) and greedy decoding. */
export const CHAT_COHORTS = ['http-sampled', 'http-greedy'] as const;

/** Chat-benchmark numbers of a config. */
export function chatHeadline({ chat }: ConfigView) {
  return {
    /** Decode t/s under default sampling: the like-for-like number across engines. */
    decode: pick(chat, 'decode_tps', 'http-sampled'),
    greedy: pick(chat, 'decode_tps', 'http-greedy'),
    ttft: pick(chat, 'ttft_ms', 'http-sampled'),
    tokJ: pick(chat, 'tokens_per_joule', 'http-sampled'),
    watts: pick(chat, 'gpu_w_avg', 'http-sampled'),
    load: pick(chat, 'load_s', 'http'),
    vram: pick(chat, 'vram_peak_mb', 'http'),
    ram: pick(chat, 'ram_peak_mb', 'http'),
  };
}

export type ChatRow = { m: ModelView; cfg: ConfigView; ch: ReturnType<typeof chatHeadline> };

/** Every config with a chat benchmark. */
export function chatRows(models: ModelView[]): ChatRow[] {
  return models.flatMap((m) => m.configs.filter((cfg) => cfg.chat).map((cfg) => ({ m, cfg, ch: chatHeadline(cfg) })));
}

/** Throttled runs stay visible, and never feed a headline number. */
const isUsable = (cfg: ConfigView) => !!cfg.chat && !cfg.chat.throttled;

/** The config that represents a model: non-throttled first, then fastest chat generation. */
export function bestConfig(model: ModelView): ConfigView | undefined {
  const speed = (cfg: ConfigView) => chatHeadline(cfg).decode?.value ?? -1;
  return [...model.configs].sort((a, b) => Number(isUsable(b)) - Number(isUsable(a)) || speed(b) - speed(a))[0];
}

/** Homepage headline numbers. */
export function siteSummary(models: ModelView[]) {
  const rows = chatRows(models);
  const best = (key: 'decode' | 'tokJ') =>
    rows
      .flatMap(({ m, cfg, ch }) => (isUsable(cfg) && ch[key] ? [{ m, cfg, metric: ch[key] }] : []))
      .sort((a, b) => b.metric.value - a.metric.value)
      .at(0);
  return { models: new Set(rows.map((r) => r.m)).size, configs: rows.length, fastestChat: best('decode'), efficient: best('tokJ') };
}
