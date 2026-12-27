export type Benchmark = {
  /** What it tests, in a word. */
  kind: string;
  name: string;
  /** What a model solves, in the singular. */
  item: string;
  limit: string;
};

/**
 * Every benchmark whose runs carry graded tries, by the tier of those runs, in the order the pages show them. An entry
 * here is all that a new one needs.
 */
export const BENCHMARKS = new Map<string, Benchmark>([
  ['terminal-bench', { kind: 'Coding', name: 'Terminal-Bench 2.1', item: 'task', limit: '15 minute limit' }],
]);
