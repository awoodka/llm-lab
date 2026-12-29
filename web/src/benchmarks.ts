export type Benchmark = {
  /** What it tests, in a word. */
  kind: string;
  name: string;
  /** What a model solves, in the singular. */
  item: string;
  limit: string;
  /** What a model that hits the limit has run out of, and what happens to its try then. */
  runsOut: { of: 'time' | 'context'; then: string };
  /** Scores someone else measured on the same questions. They are never ranked with ours. */
  published?: Published;
};

export type Published = {
  by: string;
  url: string;
  /** The day they were read. */
  on: string;
  /** Why they are not the same test as ours. */
  differs: string;
  /** Percent solved. */
  scores: [model: string, percent: number][];
};

/**
 * Every benchmark whose runs carry graded tries, by the tier of those runs, in the order the pages show them. An entry
 * here is all that a new one needs.
 */
export const BENCHMARKS = new Map<string, Benchmark>([
  ['terminal-bench', { kind: 'Coding', name: 'Terminal-Bench 2.1', item: 'task', limit: '15 minute limit', runsOut: { of: 'time', then: 'solved anyway if the tests pass' } }],
  ['chess-puzzles', {
    kind: 'Reasoning', name: 'Chess Puzzles', item: 'puzzle', limit: 'up to a full context window',
    runsOut: { of: 'context', then: 'then it had to name a move' },
    published: {
      by: 'Epoch AI', url: 'https://epoch.ai/benchmarks/chess-puzzles', on: '2026-12-29',
      differs: 'The same puzzles, but with up to 1,000,000 tokens each',
      scores: [
        ['GPT Ada', 92], ['Gemini 4 Neon', 83], ['Claude Opus 5.6', 80], ['Claude Sonnet 5.6', 57], ['Claude Haiku 5.5', 55],
        ['Muse Glimmer 1.5 30B', 40], ['Qwen4 35B A3B', 20], ['Qwen3.8 27B', 18],
      ],
    },
  }],
]);
