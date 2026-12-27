/** How the models did on each benchmark, worked out from the attempts alone. */
import { BENCHMARKS, type Benchmark } from './benchmarks.ts';
import type { Attempt, ConfigView, ModelView, Run } from './queries.ts';
import { beats } from './scoring.ts';

export type Task = { id: string; category: string; difficulty: string };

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
  /** The attempts at each task, in round order. */
  byTask: Map<string, Attempt[]>;
};

export type Board = {
  tier: string;
  benchmark: Benchmark;
  rounds: number;
  tasks: Task[];
  /** Best score first. */
  standings: Standing[];
  /** Tasks every model solved in every round, tasks no model solved, and the rest, where the models differ. */
  solvedByAll: Task[];
  solvedByNone: Task[];
  split: Task[];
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
  const tasks = [...Map.groupBy(newest.attempts, (a) => a.task).values()]
    .map(([{ task, category, difficulty }]) => ({ id: task, category, difficulty }))
    .filter((t) => entries.every((e) => e.byTask.get(t.id)?.length === rounds));
  if (tasks.length === 0) return null;

  const scored = entries.map((e) => {
    const tries = tasks.map((t) => e.byTask.get(t.id)!);
    return { ...e, shares: tries.map((of) => solvedIn(of) / rounds), solved: solvedIn(tries.flat()) / rounds, ...averages(tries.flat()) };
  }).sort((a, b) => b.solved - a.solved);
  const beaten = scored.find((s) => beats(scored[0].shares, s.shares, scored.length));
  const standings = scored.map((s) => ({ ...s, close: !beaten || s.solved > beaten.solved }));

  const everyone = (share: number) => tasks.filter((_, i) => standings.every((s) => s.shares[i] === share));
  const solvedByAll = everyone(1), solvedByNone = everyone(0);
  return { tier, benchmark, rounds, tasks, standings, solvedByAll, solvedByNone, split: tasks.filter((t) => !solvedByAll.includes(t) && !solvedByNone.includes(t)) };
}

/** Where a model stands among the others, and why. */
export function place(b: Board, s: Standing): [place: string, why: string] {
  if (b.standings.length === 1) return ['Only model tested', ''];
  if (!s.close) return ['Behind', 'by too much to be luck'];
  return b.standings[1].close ? ['Too close to call', 'the lead could be luck'] : ['Ahead', 'by too much to be luck'];
}

/** The result in a sentence or two. */
export function verdict(b: Board): string {
  const [top] = b.standings;
  const names = b.standings.filter((s) => s.close).map((s) => s.name);
  const most = `${tasksText(top.solved)} of ${b.tasks.length} ${b.benchmark.item}s`;
  if (b.standings.length === 1) return `${top.name} solves ${most}.`;
  if (names.length === 1) return `${top.name} comes first, solving ${most}.`;
  const who = names.length === b.standings.length && names.length > 2 ? `All ${names.length} models` : `${names.slice(0, -1).join(', ')} and ${names.at(-1)}`;
  return `${who} tie for first. ${top.name} solves the most, ${most}, but its lead is too small to rule out luck.`;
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
