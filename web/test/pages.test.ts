import assert from 'node:assert/strict';
import { afterEach, beforeEach, test } from 'node:test';
import { createPagesApp } from '../src/app.ts';
import { openDb, type Db } from '../src/db.ts';
import { ingest } from '../src/routes/api.ts';
import { MODEL, QWEN_MODEL, assertNoLeaks, bundle, evalsBundle, probe, qwenBundle } from './fixtures.ts';

const CHAT = 'https://chat.example.test';
const RUN = '4f7c1f0e-8a3b-4c56-9d2e-0a1b2c3d4e5f';

function seeded(): Db {
  const db = openDb(':memory:');
  ingest(db, bundle(), false);
  return db;
}

const QUICK_RUN = '11111111-2222-4333-8444-555555555555';

/**
 * One config with every benchmark, one with the quick tier only, one with speed alone:
 * every state the capability table has to render.
 */
function scoredDb(): Db {
  const db = seeded();
  ingest(db, evalsBundle({ tier: 'quick' }), false);
  ingest(db, evalsBundle({ tier: 'deep' }), false);
  ingest(db, bundle({ runId: '2b2b2b2b-1111-4222-8333-444444444444', sha: 'sha-wide', configHash: 'hash-wide', configSlug: 'wide' }), false);
  ingest(db, evalsBundle({ configHash: 'hash-wide', configSlug: 'wide', runId: '3c3c3c3c-1111-4222-8333-444444444444', sha: 'evals-wide-quick', tier: 'quick' }), false);
  ingest(db, bundle({ runId: '4d4d4d4d-1111-4222-8333-444444444444', sha: 'sha-tight', configHash: 'hash-tight', configSlug: 'tight' }), false);
  return db;
}

async function get(app: ReturnType<typeof createPagesApp>, path: string) {
  const res = await app.request(path);
  return { status: res.status, html: await res.text() };
}

beforeEach(() => {
  process.env.CHAT_URL = CHAT;
  process.env.PUBLIC_ORIGIN = 'https://site.example.test';
});

afterEach(() => {
  delete process.env.CHAT_URL;
  delete process.env.PUBLIC_ORIGIN;
});

test('the homepage has the intro, headline numbers, live status and both entries', async () => {
  const { status, html } = await get(createPagesApp(seeded(), probe('up')), '/');
  assert.equal(status, 200);
  assert.match(html, /<h1>Local Inference<\/h1>/);
  assert.match(html, /Fastest chat generation<\/div><div class="tile-value">176<[\s\S]*Gemma 3 4B IT W4A16<\/a> · vLLM/);
  assert.match(html, /Best chat efficiency[\s\S]*0\.72/, '175.9 / 245');
  assert.match(html, /<strong>Online<\/strong>/);
  assert.ok(html.includes(`href="${CHAT}">Open chat`), 'the chat entry goes straight to CHAT_URL');
  assert.match(html, /href="\/benchmarks">View benchmarks/);
  assert.match(html, /property="og:url" content="https:\/\/site\.example\.test\/"/);
  assert.doesNotMatch(html, /chart\.umd\.min\.js/, 'the homepage draws no charts');
});

test('benchmarks, methodology, model and run pages render', async () => {
  const app = createPagesApp(seeded(), probe('up'));

  const bench = await get(app, '/benchmarks');
  assert.equal(bench.status, 200);
  assert.match(bench.html, /aria-current="page">Benchmarks</);
  assert.match(bench.html, /Gemma 3 4B IT W4A16/);
  assert.match(bench.html, /Every number comes from the chat benchmark/);
  assert.match(bench.html, /chart\.umd\.min\.js/);

  const method = await get(app, '/methodology');
  assert.equal(method.status, 200);
  assert.match(method.html, /<h1>How it(&#39;|')s measured<\/h1>/);
  assert.match(method.html, /cumulative energy counter/);

  const model = await get(app, `/m/${MODEL}`);
  assert.equal(model.status, 200);
  assert.match(model.html, /<a href="\/benchmarks">← All models<\/a>/);

  assert.equal((await get(app, `/runs/${RUN}`)).status, 200);
});

test('unknown pages get the branded 404, and the pages app has no API at all', async () => {
  const app = createPagesApp(seeded(), probe('up'));
  for (const path of ['/no-such-page', '/m/no-such-model', '/runs/no-such-run']) {
    const res = await get(app, path);
    assert.equal(res.status, 404, path);
    assert.match(res.html, /<h1>Not found<\/h1>/, path);
  }
  for (const [method, path] of [['GET', '/api/hosted'], ['POST', '/api/ingest'], ['PUT', '/api/hosted'], ['PUT', '/api/hosted/pause'], ['DELETE', `/api/runs/${RUN}`]]) {
    const res = await app.request(path, { method, headers: { authorization: 'Bearer anything', 'content-type': 'application/json' }, body: method === 'GET' ? undefined : '{}' });
    assert.equal(res.status, 404, `${method} ${path}`);
  }
});

test('public pages never show tailnet addresses, local paths or emails', async () => {
  const app = createPagesApp(seeded(), probe('up'));
  for (const path of ['/', '/benchmarks', '/methodology', `/m/${MODEL}`, `/m/${MODEL}?c=default`, `/runs/${RUN}`, '/no-such-page']) {
    const { html } = await get(app, path);
    assertNoLeaks(html, path);
  }
});

test('throttled runs are tagged and never feed the headline numbers', async () => {
  const db = seeded();
  ingest(db, bundle({ runId: '5e8d2a1b-3c4d-4e5f-8a9b-0c1d2e3f4a5b', sha: 'sha-hot', configHash: 'hash-hot', configSlug: 'hot', throttled: true, decode: 999 }), false);
  const app = createPagesApp(db, probe('up'));

  const home = await get(app, '/');
  assert.doesNotMatch(home.html, /999/);
  assert.match(home.html, /Fastest chat generation[\s\S]*176/);

  const best = await get(app, '/benchmarks');
  assert.doesNotMatch(best.html, /999/, 'the per-model row uses the non-throttled config');

  const all = await get(app, '/benchmarks?all=1');
  assert.match(all.html, /class="tag">throttled</);
});

test('the capability tab ranks configs on the benchmarks the runs carry', async () => {
  const app = createPagesApp(scoredDb(), probe('up'));
  const { status, html } = await get(app, '/benchmarks');
  assert.equal(status, 200);

  assert.match(html, /aria-current="page">Capability</, 'capability is the default view once evals exist');
  assert.doesNotMatch(html, /chart\.umd\.min\.js/, 'the capability view draws no charts');

  // 24, 46 and 10 percent: the mean is 26.7. The quick-only config has 24 and 46: 35.0, but it is not ranked.
  assert.match(html, /Ranked . every benchmark/);
  assert.match(html, /26\.7/);
  assert.match(html, /Not ranked yet . missing benchmarks/);
  assert.match(html, /35\.0/);
  for (const key of ['bench_a', 'bench_b', 'bench_c']) assert.match(html, new RegExp(`<th class="num[^"]*">${key}</th>`), key);
  assert.match(html, /1 config has speed numbers but no capability evals yet/);
  assert.match(html, /How the score works/);
});

test('the speed tab keeps the table and the chat chart', async () => {
  const app = createPagesApp(scoredDb(), probe('up'));
  const { html } = await get(app, '/benchmarks?view=speed');
  assert.match(html, /aria-current="page">Speed</);
  assert.match(html, /Chat t\/s ↓/, 'chat speed is the default sort');
  assert.match(html, /data-chart="chart-chat"/);
});

test('without evals the benchmarks page falls back to speed, and says so on the capability tab', async () => {
  const app = createPagesApp(seeded(), probe('up'));
  assert.match((await get(app, '/benchmarks')).html, /aria-current="page">Speed</);
  const capability = await get(app, '/benchmarks?view=capability');
  assert.match(capability.html, /No capability evals published yet/);
});

test('the homepage leads with the score once a config is ranked, and with speed until then', async () => {
  const speedOnly = await get(createPagesApp(seeded(), probe('up')), '/');
  assert.match(speedOnly.html, /Fastest chat generation/);
  assert.doesNotMatch(speedOnly.html, /Best score/);

  const ranked = await get(createPagesApp(scoredDb(), probe('up')), '/');
  assert.match(ranked.html, /Best score[\s\S]*26\.7/);
  assert.doesNotMatch(ranked.html, /Fastest chat generation/);
});

test('the model page opens on the ranked config and shows every benchmark behind its score', async () => {
  const app = createPagesApp(scoredDb(), probe('up'));
  const { html } = await get(app, `/m/${MODEL}`);
  assert.match(html, /<h2>Capability<\/h2>/);
  assert.match(html, /Score<\/div><div class="tile-value">26\.7/, 'it defaults to the ranked config');
  assert.match(html, /<td>bench_c<div class="muted small">accuracy<\/div><\/td>/);
  assert.match(html, /Answer cap<\/div><div class="tile-value">32,768 tokens/, 'the cap the run recorded');

  const other = await get(app, `/m/${MODEL}?c=wide`);
  assert.match(other.html, /Score<\/div><div class="tile-value">35\.0/);
});

test('an evals run page lists its results', async () => {
  const { html } = await get(createPagesApp(scoredDb(), probe('up')), `/runs/${QUICK_RUN}`);
  assert.match(html, /<h2>Eval results<\/h2>/);
  assert.match(html, /<td>bench_a<\/td>/);
  assert.match(html, /bench_a-v1:abc123/, 'the pinned subset');
  assert.match(html, /24\.0%/);
});

test('the capability pages never show tailnet addresses, local paths or emails either', async () => {
  const app = createPagesApp(scoredDb(), probe('up'));
  for (const path of ['/', '/benchmarks', '/benchmarks?view=speed', `/m/${MODEL}`, `/runs/${QUICK_RUN}`]) {
    const { html } = await get(app, path);
    assertNoLeaks(html, path);
  }
});

test('every script the pages load is actually served', async () => {
  const app = createPagesApp(scoredDb(), probe('up'));
  const pages = [await get(app, '/benchmarks'), await get(app, '/benchmarks?view=speed'), await get(app, `/m/${MODEL}`)];
  const srcs = new Set(pages.flatMap((p) => [...p.html.matchAll(/<script src="([^"]+)"/g)].map((m) => m[1])));
  assert.ok(srcs.has('/static/charts.js'));
  for (const src of srcs) {
    assert.equal((await app.request(src)).status, 200, src);
  }
});

/** Gemma and two Qwen configs, all with chat runs. */
function chatDb(): Db {
  const db = seeded();
  ingest(db, qwenBundle(), false);
  ingest(db, qwenBundle({ runId: '9c9c9c9c-1111-4222-8333-444444444444', sha: 'chat-qwen-2', configHash: 'hash-qwen-2', configSlug: '64k-no-spec', decode: 32.7, greedy: 33.1 }), false);
  return db;
}

test('status.json serves the fastest chat generation, and 404s with no speed results', async () => {
  const res = await createPagesApp(chatDb(), probe('up')).request('/status.json');
  assert.equal(res.status, 200);
  assert.match(res.headers.get('content-type') ?? '', /^application\/json/);
  assert.deepEqual(await res.json(), { decode_tok_s: 175.9 });
  assert.equal((await createPagesApp(openDb(':memory:'), probe('up')).request('/status.json')).status, 404);
});

test('the speed table sorts on chat speed', async () => {
  const { html } = await get(createPagesApp(chatDb(), probe('up')), '/benchmarks?view=speed&all=1');
  assert.match(html, /TTFT ms/);
  const gemma = html.indexOf('>Gemma 3 4B IT W4A16</a>');
  const fast = html.indexOf('Qwen3.8 27B W4A16 AutoRound (fast)</a>');
  assert.ok(gemma > 0 && fast > gemma, 'rows ordered by chat t/s: 175.9, then 124.4');
  assert.match(html, /<td class="">vLLM<\/td>/);
});

test('a model page shows the chat benchmark and compares the configs of its base model', async () => {
  const app = createPagesApp(chatDb(), probe('up'));
  const { status, html } = await get(app, `/m/${QWEN_MODEL}`);
  assert.equal(status, 200);
  assert.match(html, /<h2>Chat benchmark<\/h2>/);
  assert.match(html, /Chat generation<\/div><div class="tile-value">124<[\s\S]*default sampling ± 3\.73/);
  assert.match(html, /preallocated at startup/);
  assert.match(html, /<td>default sampling<span class="muted small"> · 8 prompts<\/span><\/td>/);
  assert.match(html, /<td>greedy/);
  assert.match(html, /Accepted \/ step/);
  assert.match(html, /3\.21/);
  assert.match(html, /Load time 72 s · Peak VRAM 22\.9 GB \(preallocated/);
  assert.match(html, /data-chart="chart-chat-engines"/);
  assert.match(html, /Qwen3\.8 27B W4A16 AutoRound \(fast\) · 64k-no-spec · vLLM/);
  assert.doesNotMatch(html, /Gemma 3 4B IT W4A16 · Default/, 'other base models stay out of the comparison');
  assert.match(html, /data-chart="chart-chat-power"/, 'telemetry charts come from the chat run');
  assert.match(html, /<td>chat benchmark<\/td>/, 'run history names the kind of speed run');
  assert.match(html, /· vLLM · SAFETENSORS W4A16/);
});

test('a chat-benchmark run page labels its methods', async () => {
  const { html } = await get(createPagesApp(chatDb(), probe('up')), '/runs/8b8b8b8b-1111-4222-8333-444444444444');
  assert.match(html, /<td>Kind<\/td><td>chat benchmark<\/td>/);
  assert.match(html, /<td>default sampling<\/td>/);
  assert.match(html, /chat-c1-v1/);
});

test('the methodology explains the chat benchmark and credits its source', async () => {
  const { html } = await get(createPagesApp(seeded(), probe('up')), '/methodology');
  assert.match(html, /<h2 id="chat-benchmark">Chat benchmark<\/h2>/);
  assert.match(html, /Protocol and prompts adapted from <a href="https:\/\/github\.com\/syv-ai\/qwen38-27b-rtx3090">syv-ai\/qwen38-27b-rtx3090<\/a> \(Apache-2\.0\)/);
  assert.match(html, /never from counting chunks/);
  assert.match(html, /stock 350 W power limit with no clock lock/);
  assert.match(html, /872 questions/);
  assert.doesNotMatch(html, /allowance|250 W|1,625/i);
});

test('chat-benchmark pages never show tailnet addresses, local paths or emails', async () => {
  const app = createPagesApp(chatDb(), probe('up'));
  for (const path of ['/', '/benchmarks?view=speed&all=1', `/m/${QWEN_MODEL}`, `/m/${MODEL}`, '/runs/8b8b8b8b-1111-4222-8333-444444444444']) {
    const { status, html } = await get(app, path);
    assert.equal(status, 200, path);
    assertNoLeaks(html, path);
  }
});
