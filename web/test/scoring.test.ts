import assert from 'node:assert/strict';
import { test } from 'node:test';
import { allowance, binomialStderr, rank, score, tgAtDepth } from '../src/scoring.ts';

/** The plan's thinking-allowance vectors (section 5), verified against its published outputs. */
const QWEN_TG = [
  { depth: 0, tps: 31.8 },
  { depth: 4096, tps: 30.9 },
  { depth: 16384, tps: 28.2 },
];

test('allowance: interpolates generation speed at the prompt depth', () => {
  assert.equal(allowance({ pp0: 949, tg: QWEN_TG, ctx: 65536, promptTokens: 8000, limitS: 300 }), 8759);
});

test('allowance: never exceeds the context left', () => {
  const tg = [
    { depth: 0, tps: 180 },
    { depth: 4096, tps: 175 },
    { depth: 16384, tps: 163 },
  ];
  assert.equal(allowance({ pp0: 8196, tg, ctx: 32768, promptTokens: 8000, limitS: 300 }), 24768);
});

test('allowance: extrapolates past the deepest measurement', () => {
  assert.equal(allowance({ pp0: 949, tg: QWEN_TG, ctx: 65536, promptTokens: 20000, limitS: 300 }), 7644);
});

test('allowance: zero when the prompt alone uses up the limit', () => {
  assert.equal(allowance({ pp0: 949, tg: QWEN_TG, ctx: 65536, promptTokens: 8000, limitS: 5 }), 0);
});

test('allowance: a single measured depth is used everywhere', () => {
  assert.equal(allowance({ pp0: 949, tg: [{ depth: 0, tps: 31.8 }], ctx: 65536, promptTokens: 8000, limitS: 300 }), 9271);
});

test('tgAtDepth: clamps below the first depth and never goes under 1 t/s', () => {
  assert.equal(tgAtDepth(QWEN_TG, 0), 31.8);
  assert.equal(tgAtDepth(QWEN_TG, -100), 31.8);
  assert.equal(tgAtDepth([{ depth: 0, tps: 10 }, { depth: 1000, tps: 2 }], 10_000_000), 1);
});

const se = (value: number, n: number) => ({ value, stderr: binomialStderr(value, n) });

test('score: the mean of the benchmarks, with their errors carried through', () => {
  const s = score({ a: se(60, 100), b: se(40, 400) })!;
  assert.equal(s.value, 50);
  assert.equal(Number(s.stderr.toFixed(3)), Number((Math.hypot(binomialStderr(60, 100), binomialStderr(40, 400)) / 2).toFixed(3)));
  assert.equal(score({}), null, 'no benchmarks, no score');
});

test('rank: neighbours within one combined standard error share a rank', () => {
  const rows = [
    { name: 'first', score: { value: 70, stderr: 1 } },
    { name: 'second', score: { value: 60, stderr: 3 } },
    { name: 'third', score: { value: 57, stderr: 3 } },
    { name: 'fourth', score: { value: 40, stderr: 2 } },
  ];
  const ranked = rank(rows);
  assert.deepEqual(ranked.map((r) => [r.name, r.rankLabel]), [['first', '1'], ['second', '=2'], ['third', '=2'], ['fourth', '4']]);
  assert.deepEqual(ranked[1].tiedWith, ['third']);
});
