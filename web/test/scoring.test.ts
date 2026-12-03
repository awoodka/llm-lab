import assert from 'node:assert/strict';
import { test } from 'node:test';
import { binomialStderr, rank, score } from '../src/scoring.ts';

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
