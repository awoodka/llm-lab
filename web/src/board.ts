/** How the models did on each benchmark, worked out from the attempts alone. */
import { BENCHMARKS, type Benchmark } from './benchmarks.ts';
import type { Attempt, ConfigView, ModelView, Run } from './queries.ts';
import { beats } from './scoring.ts';

/** The average of all tries, and the two parts it is made of, or null when a try didn't record them. */
export type Split = { total: number; parts: [number, number] | null };

export type Standing = {
  m: ModelView;
  cfg: ConfigView;
  run: Run;
  /** The base model's name, or `<model>/<config>` when more than one config of that base was tested. */
  name: string;
  /** The leader, or a model that its lead over could be luck. */
  close: boolean;
  /** The share of rounds that solved each task, in the board's task order. */
  shares: number[];
  /** Tasks solved in an average round. */
  solved: number;
  timeouts: number;
  /** Tokens written per second of waiting for the model, which includes the time it reads the prompt. */
  tps: number;
  /** Model running, then model waiting. */
  minutes: Split;
  /** Thinking, then reply. */
  tokens: Split;
  /** GPU energy of an average try. */
  wh: number | null;
};

export type Board = {
  tier: string;
  benchmark: Benchmark;
  rounds: number;
  /** How many tasks count. */
  tasks: number;
  /** Best score first. */
  standings: Standing[];
};

type Tested = Pick<Standing, 'm' | 'cfg' | 'name'>;

/** One board for each benchmark that has results. */
export function boards(models: ModelView[]): Board[] {
  const configs = models.flatMap((m) => m.configs.filter((cfg) => cfg.benchmarks.length > 0).map((cfg) => ({ m, cfg })));
  const tested = configs.map(({ m, cfg }) => {
    const alone = configs.filter((x) => x.m.base.slug === m.base.slug).length === 1;
    return { m, cfg, name: alone ? m.base.name : `${m.slug}/${cfg.slug}` };
  });
  return [...BENCHMARKS].flatMap(([tier, benchmark]) => board(tier, benchmark, tested) ?? []);
}

/** Compares the runs of the newest suite. Only tasks that every one of them graded in every round count. */
function board(tier: string, benchmark: Benchmark, tested: Tested[]): Board | null {
  const runs = tested.flatMap((x) => x.cfg.benchmarks.filter((run) => run.tier === tier).map((run) => ({ ...x, run })));
  const newest = runs.map((x) => x.run).sort((a, b) => b.started_at.localeCompare(a.started_at)).at(0);
  if (!newest) return null;
  const rounds = Math.max(...newest.attempts.map((a) => a.round));
  const entries = runs
    .filter(({ run }) => run.evals[0]?.subset_id === newest.evals[0]?.subset_id)
    .map((x) => ({ ...x, byTask: Map.groupBy(x.run.attempts, (a) => a.task) }));
  const tasks = [...new Set(newest.attempts.map((a) => a.task))].filter((t) => entries.every((e) => e.byTask.get(t)?.length === rounds));
  if (tasks.length === 0) return null;

  const scored = entries.map(({ byTask, ...x }) => {
    const tries = tasks.map((t) => byTask.get(t)!);
    return { ...x, shares: tries.map((of) => solvedIn(of) / rounds), solved: solvedIn(tries.flat()) / rounds, ...averages(tries.flat()) };
  }).sort((a, b) => b.solved - a.solved);
  const [leader, ...others] = scored;
  const beaten = others.find((s) => beats(leader.shares, s.shares, scored.length));
  return { tier, benchmark, rounds, tasks: tasks.length, standings: scored.map((s) => ({ ...s, close: !beaten || s.solved > beaten.solved })) };
}

/** Where a model stands among the others, and why. */
export function place(b: Board, s: Standing): [place: string, why: string] {
  if (b.standings.length === 1) return ['Only model tested', ''];
  if (!s.close) return ['Behind', 'by too much to be luck'];
  return b.standings[1].close ? ['Too close to call', 'the lead could be luck'] : ['Ahead', 'by too much to be luck'];
}

/** Which leads count, in one sentence. */
export function verdict(b: Board): string {
  const names = b.standings.filter((s) => s.close).map((s) => s.name);
  if (b.standings.length === 1) return '';
  if (names.length === 1) return `${names[0]} leads by too much to be luck.`;
  if (names.length === b.standings.length) return 'The scores are too close to call.';
  return `${names.slice(0, -1).join(', ')} and ${names.at(-1)} are too close to call.`;
}

/** The most VRAM that these runs used at any moment, in MB, or null when no run recorded it. */
export function peakVram(of: Standing[]): number | null {
  const peak = Math.max(...of.flatMap((s) => s.run.telemetry.map((t) => t.vram_mb)));
  return peak > 0 ? peak : null;
}

/** "35", or "28.5" when two rounds disagree. */
export const tasksText = (n: number) => (Number.isInteger(n) ? String(n) : n.toFixed(1));

const solvedIn = (attempts: Attempt[]) => attempts.filter((a) => a.passed).length;
const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
/** Null when a try lacks the number, so that a gap never counts as zero. */
const sumOfAll = (xs: (number | null)[]) => (xs.every((x) => x !== null) ? sum(xs) : null);
const split = (total: number, first: number | null): Split => ({ total, parts: first === null ? null : [first, total - first] });

function averages(attempts: Attempt[]) {
  const n = attempts.length;
  const work = sum(attempts.map((a) => a.work_s)), running = sum(attempts.map((a) => a.request_s));
  const tokens = sum(attempts.map((a) => a.completion_tokens)), thinking = sumOfAll(attempts.map((a) => a.reasoning_tokens));
  const joules = sumOfAll(attempts.map((a) => a.gpu_j));
  return {
    timeouts: attempts.filter((a) => a.timed_out).length,
    tps: tokens / running,
    minutes: split(work / n / 60, running / n / 60),
    tokens: split(tokens / n, thinking && thinking / n),
    wh: joules && joules / n / 3600,
  };
}
