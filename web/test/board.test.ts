import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createPagesApp } from '../src/app.ts';
import { board, verdict } from '../src/board.ts';
import { IngestBody } from '../src/contract.ts';
import { openDb } from '../src/db.ts';
import { getModels } from '../src/queries.ts';
import { ingest } from '../src/routes/api.ts';
import { MODEL, assertNoLeaks, bundle, codingBundle, evalsBundle, probe } from './fixtures.ts';

type Bundle = ReturnType<typeof codingBundle>;

function site(...bundles: Bundle[]) {
  const db = openDb(':memory:');
  for (const b of bundles) ingest(db, b, false);
  const app = createPagesApp(db, probe('up'));
  return { board: () => board(getModels(db)), page: async (path: string) => { const r = await app.request(path); return { status: r.status, html: await r.text() }; } };
}

const upTo = (n: number) => (task: number) => task <= n;

test('a clear leader comes first, and models that can only be told apart by luck share a rank', () => {
  const b = site(codingBundle('a', upTo(38)), codingBundle('b', upTo(20)), codingBundle('c', upTo(22))).board()!;
  assert.deepEqual(b.standings.map((s) => [s.m.base.name, s.rank, s.tied, s.solved]), [['Model A', 1, false, 38], ['Model C', 2, true, 22], ['Model B', 2, true, 20]]);
  assert.equal(verdict(b), 'Model A comes first, solving 38 of 40 tasks.');
  assert.deepEqual([b.solvedByAll.length, b.split.length, b.solvedByNone.length], [20, 18, 2]);
});

test('a lead that could be luck is called a tie, and still says who solved the most', () => {
  const b = site(codingBundle('a', upTo(30)), codingBundle('b', (t, round) => t <= 28 || (t === 29 && round === 1))).board()!;
  assert.equal(verdict(b), 'Model A and Model B tie for first. Model A solves the most, 30 of 40 tasks, but its lead is too small to rule out luck.');
  assert.equal(b.standings[1].solved, 28.5, 'solved in one round of two counts as a half');

  const three = site(codingBundle('a', upTo(30)), codingBundle('b', upTo(29)), codingBundle('c', upTo(29))).board()!;
  assert.match(verdict(three), /^All 3 models tie for first\. Model A solves the most/);
});

test('only tasks that every model was graded on count, and only runs of the same task list', () => {
  const fewer = site(codingBundle('a', upTo(40)), codingBundle('b', upTo(10), { tasks: 39 })).board()!;
  assert.equal(fewer.tasks.length, 39);
  assert.equal(fewer.standings[0].solved, 39);

  const other = site(codingBundle('a', upTo(40), { subset: 'older', startedAt: '2026-01-01T00:00:00Z' }), codingBundle('b', upTo(10))).board()!;
  assert.deepEqual(other.standings.map((s) => s.m.base.name), ['Model B']);
  assert.equal(site().board(), null);
});

test('a newer coding run counts even when it throttled and the older one did not', () => {
  const older = { ...codingBundle('a', upTo(10), { startedAt: '2026-01-01T00:00:00Z' }), bundle_sha: 'older' };
  older.run = { ...older.run, id: '99999999-1111-4222-8333-444444444444', throttled: false };
  assert.equal(site(older, codingBundle('a', upTo(38))).board()!.standings[0].solved, 38);
});

test('the benchmarks page leads with the verdict and shows where the models differ', async () => {
  const { page } = site(codingBundle('a', upTo(38)), codingBundle('b', upTo(20)));
  const { html } = await page('/benchmarks');
  assert.match(html, /aria-current="page">Coding</, 'coding is the default view once it has results');
  assert.match(html, /class="verdict">Model A comes first, solving 38 of 40 tasks\./);
  assert.match(html, /Q4_K · llama\.cpp · Fast/);
  assert.match(html, /<strong>38<\/strong> of 40<div class="muted small">95%/);
  assert.match(html, /<td class="num">4 of 80<\/td><td class="num">2\.0<\/td><td class="num">50<\/td>/, 'timeouts, median minutes and tokens per second');
  assert.match(html, /<td>task-21 <span class="muted small">medium<\/span><\/td>/);
  assert.match(html, /aria-label="Round 2: ran out of time"/);
  assert.match(html, /<summary>20 tasks solved by every model, every time<\/summary>/);
  assert.match(html, /<summary>2 tasks never solved by any model<\/summary>/);
});

test('the homepage opens with the verdict', async () => {
  const { html } = await site(codingBundle('a', upTo(38)), codingBundle('b', upTo(20))).page('/');
  assert.match(html, /class="verdict">Model A comes first[\s\S]*Model A<\/div><div class="tile-value">38<span class="tile-unit"> of 40 tasks/);
});

test('a model page and its run page show the coding results', async () => {
  const { page } = site(codingBundle('a', upTo(38)), codingBundle('b', upTo(36)));
  const model = await page('/m/model-a');
  assert.match(model.html, /<h2>Coding<\/h2>[\s\S]*Tasks solved<\/div><div class="tile-value">38<span class="tile-unit"> of 40/);
  assert.match(model.html, /Rank<\/div><div class="tile-value">=1</);
  assert.doesNotMatch(model.html, /LiveBench/);

  const run = await page('/runs/00000001-1111-4222-8333-444444444444');
  assert.equal(run.html.match(/<td>task-\d+</g)?.length, 80, 'every try');
  assert.match(run.html, /<td>task-40<div class="muted small">Data science<\/div><\/td><td class="num">1<\/td>[\s\S]*?ran out of time/);
  assert.match(run.html, /yes, in 0\.4% of samples/);
  assert.match(run.html, /<td>Duration<\/td><td>10\.0 h<\/td>/);
  assert.match(run.html, /data-chart="chart-run-power"/);
});

test('LiveBench stays on its model page and leaves the ranking', async () => {
  const { page, board } = site(bundle(), evalsBundle(), codingBundle('a', upTo(38)));
  assert.deepEqual(board()!.standings.map((s) => s.m.base.name), ['Model A']);
  assert.match((await page(`/m/${MODEL}`)).html, /<h2>LiveBench<\/h2>[\s\S]*no longer ranked/);
  assert.doesNotMatch((await page('/benchmarks')).html, /bench_a/);
});

test('a Terminal-Bench run needs its attempts, and no other run may carry any', () => {
  const run = codingBundle('a', upTo(38));
  assert.equal(IngestBody.safeParse(run).success, true);
  assert.equal(IngestBody.safeParse({ ...run, attempts: [] }).success, false);
  assert.equal(IngestBody.safeParse({ ...evalsBundle(), attempts: run.attempts }).success, false);
});

test('the coding pages never show tailnet addresses, local paths or emails', async () => {
  const { page } = site(codingBundle('a', upTo(38)), codingBundle('b', upTo(20)));
  for (const path of ['/', '/benchmarks', '/methodology', '/m/model-a', '/runs/00000001-1111-4222-8333-444444444444']) {
    const { status, html } = await page(path);
    assert.equal(status, 200, path);
    assertNoLeaks(html, path);
  }
});
