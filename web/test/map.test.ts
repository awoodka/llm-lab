import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { Board, Standing } from '../src/board.ts';
import { frontier, modelMap } from '../src/map.ts';

const map = (tasks: number, ...models: [name: string, solved: number, tps: number][]) =>
  modelMap({ tasks, standings: models.map(([name, solved, tps]) => ({ name, solved, tps }) as Standing) } as Board);
const names = (dots: { s: Standing }[]) => dots.map((d) => d.s.name);

test('the axes fit the results, and every dot sits inside them', () => {
  const m = map(41, ['Muse', 35, 171], ['Qwen4', 30, 284], ['Qwen3.8', 28.5, 124]);
  assert.deepEqual(m.solved.map((t) => t.value), [20, 25, 30, 35, 41]);
  assert.deepEqual(m.speed.map((t) => t.value), [0, 100, 200, 300]);
  for (const { x, y } of m.dots) assert.ok(x > 0 && x < 1 && y > 0 && y <= 1);
  assert.equal(m.dots[0].y, 15 / 21);
});

test('the axes hold at the ends: nothing solved, everything solved, few tasks, one model', () => {
  for (const m of [map(41, ['none', 0, 90]), map(41, ['all', 41, 12]), map(5, ['few', 2, 700]), map(300, ['many', 120, 40], ['more', 260, 35])]) {
    assert.ok(m.solved.length >= 2 && m.speed.length >= 2);
    for (const at of [...m.solved, ...m.speed].map((t) => t.at)) assert.ok(at >= 0 && at <= 1);
    for (const { x, y } of m.dots) assert.ok(x > 0 && x < 1 && y >= 0 && y <= 1);
    assert.equal(new Set(m.solved.map((t) => t.value)).size, m.solved.length);
  }
});

test('the best trade-offs are the models that nothing beats on both, slowest first', () => {
  const { dots } = map(41, ['fast', 30, 284], ['smart', 35, 171], ['beaten', 28, 124], ['twin', 35, 171], ['slower twin', 35, 150]);
  assert.deepEqual(names(frontier(dots)), ['smart', 'twin', 'fast']);
});

test('eight models keep their names apart on a phone', () => {
  const { dots } = map(41, ['Muse Glimmer 1.5 30B', 35, 171], ['Qwen4 35B A3B', 30, 284], ['Qwen3.8 27B', 28.5, 124], ['Gemma 4 27B', 38, 60], ['Mistral Small 4', 24, 250], ['Phi 5 14B', 33, 230], ['Olmo 4 32B', 22, 90], ['Llama 5 Scout', 26, 180]);
  const boxes = dots.map(({ s, x, y, side }) => ({
    name: s.name, width: s.name.length * 7,
    left: x * 310 + (side.endsWith('right') ? 12 : -12 - s.name.length * 7),
    bottom: y * 400 + (side.startsWith('above') ? 6 : side.startsWith('below') ? -24 : -9),
  }));
  const clashes = boxes.flatMap((a, i) => boxes.slice(i + 1).filter((b) => a.left < b.left + b.width && b.left < a.left + a.width && Math.abs(a.bottom - b.bottom) < 18).map((b) => `${a.name} and ${b.name}`));
  assert.deepEqual(clashes, []);
});
