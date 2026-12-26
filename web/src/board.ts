/** The Terminal-Bench ranking, worked out from the attempts alone. */
import type { Attempt, ConfigView, ModelView, Run } from './queries.ts';
import { beats, likelyRange } from './scoring.ts';

export type Task = { id: string; category: string; difficulty: string };

export type Standing = {
  m: ModelView;
  cfg: ConfigView;
  run: Run;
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
  rounds: number;
  tasks: Task[];
  standings: Standing[];
  /** Tasks every model solved in every round, tasks no model solved, and the rest, where the models differ. */
  solvedByAll: Task[];
  solvedByNone: Task[];
  split: Task[];
};

/** Ranks the runs of the newest suite. Only tasks that every one of them graded in every round count. */
export function board(models: ModelView[]): Board | null {
  const runs = models.flatMap((m) => m.configs.flatMap((cfg) => (cfg.coding ? [{ m, cfg, run: cfg.coding }] : [])));
  const newest = runs.map((x) => x.run).sort((a, b) => b.started_at.localeCompare(a.started_at)).at(0);
  if (!newest) return null;
  const rounds = newest.evals[0]?.attempts_per_task ?? 1;
  const entries = runs
    .filter(({ run }) => run.evals[0]?.subset_id === newest.evals[0]?.subset_id)
    .map((x) => ({ ...x, byTask: Map.groupBy(x.run.attempts, (a) => a.task) }));
  const tasks = [...Map.groupBy(newest.attempts, (a) => a.task).values()]
    .map(([{ task, category, difficulty }]) => ({ id: task, category, difficulty }))
    .filter((t) => entries.every((e) => e.byTask.get(t.id)?.length === rounds));
  if (tasks.length === 0) return null;

  /** For each entry, the share of rounds that solved each task. */
  const shares = entries.map((e) => tasks.map((t) => e.byTask.get(t.id)!.filter((a) => a.passed).length / rounds));
  const ranks = shares.map((mine) => 1 + shares.filter((theirs) => beats(theirs, mine)).length);
  const standings = entries.map((e, i): Standing => {
    const attempts = tasks.flatMap((t) => e.byTask.get(t.id)!);
    return {
      ...e,
      rank: ranks[i],
      tied: ranks.filter((r) => r === ranks[i]).length > 1,
      solved: sum(shares[i]),
      range: likelyRange(shares[i]),
      timeouts: attempts.filter((a) => a.timed_out).length,
      minutes: median(attempts.map((a) => a.work_s)) / 60,
      tps: sum(attempts.map((a) => a.completion_tokens)) / sum(attempts.map((a) => a.request_s)),
    };
  }).sort((a, b) => a.rank - b.rank || b.solved - a.solved);

  const everyone = (share: number) => tasks.filter((_, i) => shares.every((s) => s[i] === share));
  const solvedByAll = everyone(1), solvedByNone = everyone(0);
  return { rounds, tasks, standings, solvedByAll, solvedByNone, split: tasks.filter((t) => !solvedByAll.includes(t) && !solvedByNone.includes(t)) };
}

/** The result in a sentence or two. */
export function verdict(b: Board): string {
  const [top] = b.standings;
  const first = b.standings.filter((s) => s.rank === 1);
  const most = `${tasksText(top.solved)} of ${b.tasks.length} tasks`;
  if (b.standings.length === 1) return `${top.m.base.name} solves ${most}.`;
  if (first.length === 1) return `${top.m.base.name} comes first, solving ${most}.`;
  const names = first.map((s) => s.m.base.name);
  const who = first.length === b.standings.length && first.length > 2 ? `All ${first.length} models` : `${names.slice(0, -1).join(', ')} and ${names.at(-1)}`;
  return `${who} tie for first. ${top.m.base.name} solves the most, ${most}, but its lead is too small to rule out luck.`;
}

/** "35", or "28.5" when two rounds disagree. */
export const tasksText = (n: number) => (Number.isInteger(n) ? String(n) : n.toFixed(1));

const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

function median(xs: number[]): number {
  const sorted = xs.toSorted((a, b) => a - b), mid = (xs.length - 1) / 2;
  return (sorted[Math.floor(mid)] + sorted[Math.ceil(mid)]) / 2;
}
