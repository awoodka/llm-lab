/**
 * Capability scoring: how well a config does the work, and how long it may think while doing it.
 *
 * Pure functions only, so they can be unit-tested against the plan's vectors. Benchmark values and
 * their standard errors arrive from the lab as fractions (0-1); everything here works in percent.
 */

/** One benchmark result in percent. */
export type BenchScore = { value: number; stderr: number };

export type Score = { value: number; stderr: number };

/** Binomial standard error in percent, for a benchmark without one of its own. */
export function binomialStderr(valuePercent: number, n: number): number {
  const p = valuePercent / 100;
  return Math.sqrt((p * (1 - p)) / n) * 100;
}

/** Mean of the benchmark scores, with the standard error carried through from each. Null when there are none. */
export function score(scores: Record<string, BenchScore>): Score | null {
  const all = Object.values(scores);
  if (all.length === 0) return null;
  const value = all.reduce((sum, s) => sum + s.value, 0) / all.length;
  const stderr = Math.sqrt(all.reduce((sum, s) => sum + s.stderr ** 2, 0)) / all.length;
  return { value, stderr };
}

export type Ranked<T> = T & { rank: number; rankLabel: string; tiedWith: string[] };

/**
 * Sort by score and label ties: neighbours closer than one combined standard error share a rank.
 * `name` only feeds the "too close to call" note.
 */
export function rank<T extends { score: Score; name: string }>(rows: T[]): Ranked<T>[] {
  const sorted = [...rows].sort((a, b) => b.score.value - a.score.value);
  const out: Ranked<T>[] = [];
  sorted.forEach((row, i) => {
    const prev = out[i - 1];
    const tied = !!prev && Math.abs(prev.score.value - row.score.value) < Math.hypot(prev.score.stderr, row.score.stderr);
    const rankNumber = tied ? prev.rank : i + 1;
    if (tied) {
      prev.rankLabel = `=${prev.rank}`;
      prev.tiedWith.push(row.name);
    }
    out.push({ ...row, rank: rankNumber, rankLabel: tied ? `=${rankNumber}` : String(rankNumber), tiedWith: tied ? [prev.name] : [] });
  });
  return out;
}

// -- thinking allowance --------------------------------------------------------------------------

export type SpeedPoint = { depth: number; tps: number };

/** Generation speed at a context depth, from a speed run's measured depths. */
export function tgAtDepth(points: SpeedPoint[], depth: number): number {
  const pts = [...points].sort((a, b) => a.depth - b.depth);
  if (pts.length === 0) return 0;
  if (pts.length === 1 || depth <= pts[0].depth) return pts[0].tps;
  for (let i = 1; i < pts.length; i++) {
    if (depth <= pts[i].depth) {
      const a = pts[i - 1];
      const b = pts[i];
      return a.tps + ((depth - a.depth) / (b.depth - a.depth)) * (b.tps - a.tps);
    }
  }
  // Past the deepest measurement, continue the last segment's slope, but never below 1 t/s.
  const a = pts[pts.length - 2];
  const b = pts[pts.length - 1];
  const slope = (b.tps - a.tps) / (b.depth - a.depth);
  return Math.max(1, b.tps + (depth - b.depth) * slope);
}

export type AllowanceInput = {
  /** Prompt-processing t/s at depth 0. */
  pp0: number;
  /** Generation t/s by depth, from the same speed run. */
  tg: SpeedPoint[];
  /** The config's context length. */
  ctx: number;
  /** This request's prompt, as the model sees it. */
  promptTokens: number;
  /** Wall-clock budget for the task. */
  limitS: number;
};

/**
 * How many tokens a config may spend on one task: what it can generate in the time left after
 * reading the prompt, capped by the context it has left. Thinking counts toward it.
 */
export function allowance({ pp0, tg, ctx, promptTokens, limitS }: AllowanceInput): number {
  if (pp0 <= 0) return 0;
  const secondsLeft = limitS - promptTokens / pp0;
  if (secondsLeft <= 0) return 0;
  const contextLeft = ctx - promptTokens;
  if (contextLeft <= 0) return 0;
  return Math.max(0, Math.min(Math.floor(secondsLeft * tgAtDepth(tg, promptTokens)), contextLeft));
}
