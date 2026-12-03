/**
 * Capability scoring: how well a config does the work.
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
