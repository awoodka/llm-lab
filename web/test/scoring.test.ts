import assert from 'node:assert/strict';
import { test } from 'node:test';
import { beats, likelyRange } from '../src/scoring.ts';

const times = (n: number, x: number) => Array<number>(n).fill(x);

// The same cases as test_a_lead_is_clear_only_when_resampling_the_tasks_rarely_undoes_it in lab/tests/test_tbench_finish.py.
for (const [better, worse, same, clear] of [[7, 0, 34, true], [4, 0, 37, false], [14, 3, 24, true], [10, 5, 26, false], [0, 0, 41, false]] as const) {
  test(`beats: ${better} tasks better and ${worse} worse is ${clear ? 'a clear lead' : 'too close to call'}`, () => {
    const a = [...times(better, 1), ...times(worse, 0), ...times(same, 1)];
    const b = [...times(better, 0), ...times(worse, 1), ...times(same, 1)];
    assert.equal(beats(a, b, 3), clear);
    assert.equal(beats(b, a, 3), false);
  });
}

test('the more models there are, the surer each lead has to be', () => {
  const [a, b] = [times(41, 1), [...times(4, 0), ...times(37, 1)]];
  assert.deepEqual([2, 3].map((models) => beats(a, b, models)), [true, false], 'luck undoes this lead 1.5% of the time');
});

test('the likely range surrounds the score and stays within the number of tasks', () => {
  const half = likelyRange([...times(20, 1), ...times(20, 0)]);
  assert.deepEqual(half, { lo: 14, hi: 26 }, 'the 95% interval of 40 coin flips');
  assert.deepEqual(likelyRange(times(40, 1)), { lo: 40, hi: 40 });
});
