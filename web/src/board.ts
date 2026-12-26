/** The Terminal-Bench ranking, worked out from the attempts alone. */
import type { Attempt, ConfigView, ModelView, RunSummary } from './queries.ts';
import { beats, likelyRange } from './scoring.ts';

export type Contender = { m: ModelView; cfg: ConfigView; run: RunSummary };

export type Task = { id: string; category: string; difficulty: string };

export type Standing = Contender & {
  /** One more than the number of models that clearly beat this one, so models that can't be told apart share it. */
  rank: number;
  tied: boolean;
  /** Tasks solved in an average round. */
  solved: number;
  range: { lo: number; hi: number };
  timeouts: number;
  /** Median minutes of work on a task. */
  minutes: number;
  /** Tokens written per second of waiting for the model, which includes the time it reads the prompt. */
  tps: number;
  /** The attempts at each task, in round order. */
  byTask: Map<string, Attempt[]>;
};

export type Board = {
  suite: string;
  rounds: number;
  tasks: Task[];
  standings: Standing[];
  /** Tasks every model solved in every round, tasks no model solved, and the rest, where the models differ. */
  solvedByAll: Task[];
  solvedByNone: Task[];
  split: Task[];
};

export function contenders(models: ModelView[]): Contender[] {
  return models.flatMap((m) => m.configs.flatMap((cfg) => (cfg.coding ? [{ m, cfg, run: cfg.coding }] : [])));
}

const suiteOf = (run: RunSummary) => run.evals[0]?.subset_id ?? '';

/** Ranks the runs of the newest suite. Only tasks that every one of them graded in every round count. */
export function board(all: Contender[]): Board | null {
  const newest = [...all].sort((a, b) => b.run.started_at.localeCompare(a.run.started_at))[0];
  if (!newest) return null;
  const entries = all.filter((x) => suiteOf(x.run) === suiteOf(newest.run)).map((x) => ({ x, byTask: groupByTask(x.run.attempts) }));
  const rounds = newest.run.evals[0]?.attempts_per_task ?? 1;
  const tasks = [...new Map(newest.run.attempts.map((a) => [a.task, { id: a.task, category: a.category, difficulty: a.difficulty }])).values()]
    .filter((t) => entries.every((e) => e.byTask.get(t.id)?.length === rounds));
  if (tasks.length === 0) return null;

  const shares = entries.map((e) => tasks.map((t) => solvedShare(e.byTask.get(t.id)!)));
  const ranks = shares.map((mine) => 1 + shares.filter((theirs) => theirs !== mine && beats(theirs, mine)).length);
  const standings = entries.map(({ x, byTask }, i): Standing => {
    const attempts = tasks.flatMap((t) => byTask.get(t.id)!);
    const work = attempts.map((a) => a.work_s).sort((a, b) => a - b);
    return {
      ...x, byTask, rank: ranks[i], tied: ranks.filter((r) => r === ranks[i]).length > 1,
      solved: sum(shares[i]), range: likelyRange(shares[i]),
      timeouts: attempts.filter((a) => a.timed_out).length,
      minutes: (work[Math.floor((work.length - 1) / 2)] + work[Math.ceil((work.length - 1) / 2)]) / 2 / 60,
      tps: sum(attempts.map((a) => a.completion_tokens)) / sum(attempts.map((a) => a.request_s)),
    };
  }).sort((a, b) => a.rank - b.rank || b.solved - a.solved);

  const everyShare = (value: number) => (_: Task, i: number) => shares.every((s) => s[i] === value);
  return {
    suite: newest.run.evals[0]?.task ?? '', rounds, tasks, standings,
    solvedByAll: tasks.filter(everyShare(1)),
    solvedByNone: tasks.filter(everyShare(0)),
    split: tasks.filter((t, i) => !everyShare(1)(t, i) && !everyShare(0)(t, i)),
  };
}

/** The result in a sentence or two. */
export function verdict(b: Board): string {
  const [top] = b.standings;
  const first = b.standings.filter((s) => s.rank === 1);
  const most = `${tasksText(top.solved)} of ${b.tasks.length} tasks`;
  if (b.standings.length === 1) return `${top.m.base.name} solves ${most}.`;
  if (first.length === 1) return `${top.m.base.name} comes first, solving ${most}.`;
  const who = first.length === b.standings.length && first.length > 2 ? `All ${first.length} models` : list(first.map((s) => s.m.base.name));
  return `${who} tie for first. ${top.m.base.name} solves the most, ${most}, but its lead is too small to rule out luck.`;
}

/** "35", or "28.5" when two rounds disagree. */
export const tasksText = (n: number) => (Number.isInteger(n) ? String(n) : n.toFixed(1));

function groupByTask(attempts: Attempt[]): Map<string, Attempt[]> {
  const out = new Map<string, Attempt[]>();
  for (const a of attempts) out.set(a.task, [...(out.get(a.task) ?? []), a]);
  return out;
}

const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
const solvedShare = (attempts: Attempt[]) => attempts.filter((a) => a.passed).length / attempts.length;
const list = (names: string[]) => `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
