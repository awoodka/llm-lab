import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createApiApp, createPagesApp } from '../src/app.ts';
import { BENCHMARKS } from '../src/benchmarks.ts';
import { boards, verdict } from '../src/board.ts';
import { IngestBody } from '../src/contract.ts';
import { openDb } from '../src/db.ts';
import { getModels } from '../src/queries.ts';
import { ingest } from '../src/routes/api.ts';
import { MODEL, TOKEN, assertNoLeaks, bundle, codingBundle, evalsBundle, probe } from './fixtures.ts';

type Bundle = ReturnType<typeof codingBundle>;

function site(...bundles: Bundle[]) {
  const db = openDb(':memory:');
  for (const b of bundles) ingest(db, b, false);
  const app = createPagesApp(db, probe('up'));
  return { board: () => boards(getModels(db))[0], page: async (path: string) => { const r = await app.request(path); return { status: r.status, html: await r.text() }; } };
}

/** What a page's tables say: a list of cells for each row. */
const rows = (html: string) => [...html.matchAll(/<tr[^>]*>(.*?)<\/tr>/gs)].map(([, row]) => [...row.matchAll(/<t[hd][^>]*>(.*?)<\/t[hd]>/gs)].map(([, cell]) => words(cell)));
const words = (html: string) => html.replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim();

const upTo = (n: number) => (task: number) => task <= n;
const from = (first: number, last: number) => (task: number) => task >= first && task <= last;

test('a clear leader comes first, and the rest are behind it', () => {
  const b = site(codingBundle('a', upTo(38)), codingBundle('b', upTo(20)), codingBundle('c', upTo(22))).board();
  assert.deepEqual(b.standings.map((s) => [s.name, s.close, s.solved]), [['Model A', true, 38], ['Model C', false, 22], ['Model B', false, 20]]);
  assert.equal(verdict(b), 'Model A leads by too much to be luck.');
});

test('everything from the first clearly beaten score down is behind, even a model that luck could explain', () => {
  // Model A solves 30. It clearly beats 23 of the same tasks, but not 22 or 23 that are partly other tasks.
  const lower = site(codingBundle('a', upTo(30)), codingBundle('b', upTo(23)), codingBundle('c', from(15, 36))).board();
  assert.deepEqual(lower.standings.map((s) => [s.name, s.solved, s.close]), [['Model A', 30, true], ['Model B', 23, false], ['Model C', 22, false]]);
  const alone = site(codingBundle('a', upTo(30)), codingBundle('c', from(15, 36))).board();
  assert.equal(alone.standings[1].close, true);

  const equal = site(codingBundle('a', upTo(30)), codingBundle('b', from(14, 36)), codingBundle('c', upTo(23))).board();
  assert.deepEqual(equal.standings.map((s) => [s.name, s.solved, s.close]), [['Model A', 30, true], ['Model B', 23, false], ['Model C', 23, false]]);
});

test('an average try splits into parts that add up to it', () => {
  const [a] = site(codingBundle('a', upTo(38))).board().standings;
  // 76 tries of 2 minutes and 4 of 15, each with 10 seconds of requests, 500 tokens, half of them thinking, and 10 Wh.
  assert.equal(a.minutes.total.toFixed(3), '2.650');
  assert.equal(a.minutes.parts![0].toFixed(3), '0.167');
  assert.equal((a.minutes.parts![0] + a.minutes.parts![1]).toFixed(3), '2.650');
  assert.deepEqual([a.tokens, a.wh, a.tps], [{ total: 500, parts: [250, 250] }, 10, 50]);
});

test('energy and thinking that a try did not record are unknown, not zero', () => {
  const run = codingBundle('a', upTo(38));
  run.attempts[0] = { ...run.attempts[0], gpu_j: null, reasoning_tokens: null };
  const [a] = site(run).board().standings;
  assert.deepEqual([a.wh, a.tokens], [null, { total: 500, parts: null }]);
});

test('two quants of one base model go by the names the lab gives them', () => {
  const other = codingBundle('b', upTo(20));
  other.base_model = codingBundle('a', upTo(1)).base_model;
  const b = site(codingBundle('a', upTo(38)), other, codingBundle('c', upTo(10))).board();
  assert.deepEqual(b.standings.map((s) => s.name), ['model-a/fast', 'model-b/fast', 'Model C']);
});

test('a lead that could be luck is called too close', () => {
  const b = site(codingBundle('a', upTo(30)), codingBundle('b', (t, round) => t <= 28 || (t === 29 && round === 1))).board();
  assert.equal(verdict(b), 'The scores are too close to call.');
  assert.equal(b.standings[1].solved, 28.5, 'solved in one round of two counts as a half');

  const three = site(codingBundle('a', upTo(30)), codingBundle('b', upTo(29)), codingBundle('c', upTo(5))).board();
  assert.equal(verdict(three), 'Model A and Model B are too close to call.');
});

test('only tasks that every model was graded on count, and only runs of the same task list', () => {
  const fewer = site(codingBundle('a', upTo(40)), codingBundle('b', upTo(10), { tasks: 39 })).board();
  assert.equal(fewer.tasks, 39);
  assert.equal(fewer.standings[0].solved, 39);

  const other = site(codingBundle('a', upTo(40), { subset: 'older', startedAt: '2026-01-01T00:00:00Z' }), codingBundle('b', upTo(10))).board();
  assert.deepEqual(other.standings.map((s) => s.name), ['Model B']);
  assert.equal(site().board(), undefined);
});

test('a newer coding run counts even when it throttled and the older one did not', () => {
  const older = { ...codingBundle('a', upTo(10), { startedAt: '2026-01-01T00:00:00Z' }), bundle_sha: 'older' };
  older.run = { ...older.run, id: '99999999-1111-4222-8333-444444444444', throttled: false };
  assert.equal(site(older, codingBundle('a', upTo(38))).board().standings[0].solved, 38);
});

test('the benchmarks page shows every model on one benchmark, and what it runs with', async () => {
  const { page } = site(codingBundle('a', upTo(38)), codingBundle('b', upTo(20)));
  const { html } = await page('/benchmarks');
  assert.match(words(html), /Coding Terminal-Bench 2\.1\. 40 tasks, 2 tries each, 15 minute limit\./);
  assert.match(words(html), /Ahead by too much to be luck .* Behind by too much to be luck/);
  const [a, b, setupA, setupB] = rows(html).filter(([name]) => /^Model/.test(name));
  assert.deepEqual(a, ['Model A', '38', '50', '2.7', '500', '10.0'], 'score, tokens per second, minutes, tokens and Wh');
  assert.deepEqual(b, ['Model B', '20', '50', '8.5', '500', '10.0']);
  assert.deepEqual([setupA, setupB], [['Model A', '19.5', 'Q4_K', '–', 'Fast'], ['Model B', '19.5', 'Q4_K', '–', 'Fast']]);
  assert.doesNotMatch(html, /Most green on top|<script/);
  assert.equal((await page('/benchmarks?view=speed&all=1')).html, html, 'old links show the same page');
});

test('one model alone is neither ahead nor behind', async () => {
  const { board, page } = site(codingBundle('a', upTo(38)));
  const { html } = await page('/benchmarks');
  assert.equal(board().standings[0].close, true, 'it leads, with nobody to beat');
  assert.equal(html.match(/Only model tested/g)?.length, 1);
  assert.doesNotMatch(html, /luck/);
});

test('energy and thinking that were not recorded show as a dash', async () => {
  const run = codingBundle('a', upTo(38));
  run.attempts = run.attempts.map((a) => ({ ...a, gpu_j: null, reasoning_tokens: null }));
  const { html } = await site(run).page('/benchmarks');
  assert.deepEqual(rows(html).find(([name]) => name === 'Model A'), ['Model A', '38', '50', '159', '500', '–']);
  assert.match(words(html), /thinking reply Model A – – /);
});

test('a launch command links to the commit it comes from, when the run recorded one', async () => {
  const known = codingBundle('a', upTo(38));
  known.engine_build = { ...known.engine_build, commit_sha: '5db33c8', extra: { launcher_repo: 'syv-ai/HyperQwen', launcher_commit: '5db33c8ecd7c' } };
  const { html } = await site(known, codingBundle('b', upTo(20))).page('/benchmarks');
  assert.deepEqual([...html.matchAll(/href="(https:\/\/github\.com[^"]*)"/g)].map((m) => m[1]), ['https://github.com/syv-ai/HyperQwen/tree/5db33c8ecd7c']);
  assert.equal(html.match(/run\.sh/g)?.length, 2);
});

test('a new benchmark needs one entry: its runs are taken, and every page shows them', async (t) => {
  process.env.INGEST_TOKEN = TOKEN;
  const db = openDb(':memory:');
  const publish = async (b: Bundle) => (await createApiApp(db).request('/api/ingest', { method: 'POST', headers: { authorization: `Bearer ${TOKEN}` }, body: JSON.stringify(b) })).status;
  const writing = (b: Bundle) => ({ ...b, bundle_sha: `${b.bundle_sha}-writing`, run: { ...b.run, id: b.run.id.replace(/^0/, '1'), tier: 'writing' } });
  const page = async (path: string) => (await createPagesApp(db, probe('up')).request(path)).text();

  for (const b of [codingBundle('a', upTo(38)), codingBundle('b', upTo(36))]) assert.equal(await publish(b), 200);
  const onWriting = [codingBundle('a', upTo(20)), codingBundle('b', upTo(38)), codingBundle('c', upTo(36))].map(writing);
  assert.equal(await publish(onWriting[0]), 400, 'an unknown benchmark is refused');

  BENCHMARKS.set('writing', { kind: 'Writing', name: 'Prose 1.0', item: 'prompt', limit: 'no tools', runsOut: { of: 'time', then: '' } });
  t.after(() => BENCHMARKS.delete('writing'));
  for (const b of onWriting) assert.equal(await publish(b), 200);

  const html = await page('/benchmarks');
  const [heads, ...top] = rows(html.slice(0, html.indexOf('</table>')));
  assert.deepEqual(heads.slice(1), ['Coding tasks solved, of 40', 'Writing prompts solved, of 40']);
  assert.deepEqual(top, [['Model B', '36', '38'], ['Model A', '38', '20'], ['Model C', 'Not tested', '36']], 'most green on top, then the order of the first benchmark');
  assert.match(words(html), /Writing Prose 1\.0\. 40 prompts, 2 tries each, no tools\./);
  assert.match(words(await page('/m/model-c')), /Coding Not tested\. Writing Prompts solved 36 of 40/);
  assert.match(words(await page(`/runs/${onWriting[2].run.id}`)), /Kind Prose 1\.0/);
});

test('chess puzzles run out of context, and stand beside scores that others published', async () => {
  const chess = (b: Bundle): Bundle => ({ ...b, bundle_sha: `${b.bundle_sha}-chess`, run: { ...b.run, id: b.run.id.replace(/^0/, '2'), tier: 'chess-puzzles' } });
  const { page } = site(chess(codingBundle('a', upTo(30))), chess(codingBundle('b', upTo(8))));
  const html = words((await page('/benchmarks')).html);
  assert.match(html, /Reasoning Chess Puzzles\. 40 puzzles, 2 tries each, up to a full context window\./);
  assert.match(html, /Scores published by Epoch AI The same puzzles, but with up to 1,000,000 tokens each\. Not measured here, so only a rough comparison\./);
  assert.match(html, /Claude Opus 5\.6 80%/);
  assert.match(words((await page('/m/model-a')).html), /Out of context 20 of 80 tries then it had to name a move/);
  assert.match(words((await page('/runs/20000001-1111-4222-8333-444444444444')).html), /ran out of context/);
});

test('the homepage maps every model, and each dot opens its model', async () => {
  const { html } = await site(codingBundle('a', upTo(38)), codingBundle('b', upTo(20))).page('/');
  assert.match(html, /<figcaption>Coding tasks solved, of 40<\/figcaption>/);
  assert.match(words(html), /Model A Q4_K · 19\.5 GB 38 tasks · 50 tok\/s Model B Q4_K · 19\.5 GB 20 tasks · 50 tok\/s/);
  assert.deepEqual([...html.matchAll(/class="spot [^>]*href="([^"]*)"/g)].map((m) => m[1]), ['/m/model-a?c=fast', '/m/model-b?c=fast']);
  assert.match(html, /Model A leads by too much to be luck\./);
  assert.doesNotMatch(html, /dashed line/, 'one best model has nothing to trade off');
});

test('a model page and its run page show the coding results', async () => {
  const { page } = site(codingBundle('a', upTo(38)), codingBundle('b', upTo(36)));
  const model = await page('/m/model-a');
  assert.match(model.html, /<h2>Coding<\/h2>[\s\S]*Tasks solved<\/div><div class="tile-value">38<span class="tile-unit"> of 40/);
  assert.match(model.html, /Among 2 models<\/div><div class="tile-value">Too close to call</);
  assert.doesNotMatch(model.html, /LiveBench/);

  const run = await page('/runs/00000001-1111-4222-8333-444444444444');
  assert.equal(run.html.match(/<td>task-\d+</g)?.length, 80, 'every try');
  assert.match(run.html, /<td>task-40<div class="muted small">Data science<\/div><\/td><td class="num">1<\/td>[\s\S]*?ran out of time/);
  assert.match(run.html, /yes, in 0\.4% of samples/);
  assert.match(run.html, /<td>Duration<\/td><td>10\.0 h<\/td>/);
  assert.match(run.html, /data-chart="chart-run-power"/);
});

test('LiveBench stays on its model page and off the benchmarks page', async () => {
  const { page, board } = site(bundle(), evalsBundle(), codingBundle('a', upTo(38)));
  assert.deepEqual(board().standings.map((s) => s.name), ['Model A']);
  assert.match((await page(`/m/${MODEL}`)).html, /<h2>LiveBench<\/h2>[\s\S]*bench_a/);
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
