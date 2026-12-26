/**
 * Capability scoring: how many tasks a model solves, and whether one model's lead over another is more than luck.
 *
 * Pure functions only, so they can be unit-tested against the plan's vectors.
 */

/** One LiveBench result in percent. */
export type BenchScore = { value: number; stderr: number };

/** Binomial standard error in percent, for a benchmark without one of its own. */
export function binomialStderr(valuePercent: number, n: number): number {
  const p = valuePercent / 100;
  return Math.sqrt((p * (1 - p)) / n) * 100;
}

/** 95% over the three pairs that three models make. Same as CONFIDENCE in lab/src/lab/tbench/report.py. */
const PAIR_CONFIDENCE = 0.983;

/**
 * Every total that drawing as many tasks as there are, with replacement, can give, and its chance. Worked out exactly,
 * one draw at a time, so no random seed decides a close call.
 */
function resampledTotals(perTask: number[]): [total: number, chance: number][] {
  const key = (x: number) => Math.round(x * 1e6) / 1e6;
  const draws = new Map<number, number>();
  for (const x of perTask) draws.set(key(x), (draws.get(key(x)) ?? 0) + 1 / perTask.length);
  let totals = new Map([[0, 1]]);
  for (let i = 0; i < perTask.length; i++) {
    const next = new Map<number, number>();
    for (const [total, chance] of totals) {
      for (const [x, p] of draws) next.set(key(total + x), (next.get(key(total + x)) ?? 0) + chance * p);
    }
    totals = next;
  }
  return [...totals].sort((a, b) => a[0] - b[0]);
}

/** Whether `a` is clearly better than `b`: both hold the share of rounds that solved each task, in the same task order. */
export function beats(a: number[], b: number[]): boolean {
  if (a.length === 0) return false;
  const notAhead = resampledTotals(a.map((x, i) => x - b[i])).reduce((sum, [total, chance]) => (total <= 0 ? sum + chance : sum), 0);
  return notAhead < (1 - PAIR_CONFIDENCE) / 2;
}

/** The tasks solved that 95 of 100 equally hard sets of tasks would give. */
export function likelyRange(perTask: number[]): { lo: number; hi: number } {
  const totals = resampledTotals(perTask);
  const quantile = (q: number) => {
    let sum = 0;
    return (totals.find(([, chance]) => (sum += chance) >= q) ?? totals[totals.length - 1])[0];
  };
  return { lo: quantile(0.025), hi: quantile(0.975) };
}
