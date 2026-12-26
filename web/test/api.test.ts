import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { before, test } from 'node:test';
import { createApiApp, createPagesApp } from '../src/app.ts';
import { openDb } from '../src/db.ts';
import { getPause, getRun } from '../src/queries.ts';
import { MODEL, assertNoLeaks, bundle, codingBundle, probe, TOKEN } from './fixtures.ts';

const AUTH = { authorization: `Bearer ${TOKEN}`, 'content-type': 'application/json' };
const JSON_ONLY = { 'content-type': 'application/json' };

before(() => {
  process.env.INGEST_TOKEN = TOKEN;
});

function send(app: ReturnType<typeof createApiApp>, method: string, path: string, body: unknown, headers: Record<string, string> = AUTH) {
  return app.request(path, { method, headers, body: JSON.stringify(body) });
}

test('the API app ingests with the token, refuses without it, and serves no pages', async () => {
  const api = createApiApp(openDb(':memory:'));
  assert.equal((await send(api, 'POST', '/api/ingest', bundle(), JSON_ONLY)).status, 401);
  const ok = await send(api, 'POST', '/api/ingest', bundle());
  assert.equal(ok.status, 200);
  assert.equal((await ok.json()).status, 'created');
  const root = await api.request('/');
  assert.equal(root.status, 404);
  assert.doesNotMatch(await root.text(), /<html/);
});

test('pause reports are validated and drive the public status line', async () => {
  const db = openDb(':memory:');
  const api = createApiApp(db);
  await send(api, 'POST', '/api/ingest', bundle());
  const ref = 'gemma-3-4b-it-w4a16/default';

  assert.equal((await send(api, 'PUT', '/api/hosted/pause', { paused: true, reason: 'bench', ref }, JSON_ONLY)).status, 401);
  assert.equal((await send(api, 'PUT', '/api/hosted/pause', { paused: true, reason: 'party', ref })).status, 400);
  assert.equal((await send(api, 'PUT', '/api/hosted/pause', { paused: true, reason: 'bench', ref: '../../etc/passwd' })).status, 400);

  assert.equal((await send(api, 'PUT', '/api/hosted/pause', { paused: true, reason: 'bench', ref })).status, 200);
  assert.equal(getPause(db)?.model_name, 'Gemma 3 4B IT W4A16');

  const offline = await (await createPagesApp(db, probe('offline')).request('/')).text();
  assert.match(offline, /Paused:<\/strong> benchmarking <a href="\/m\/gemma-3-4b-it-w4a16">Gemma 3 4B IT W4A16<\/a> right now/);
  const up = await (await createPagesApp(db, probe('up')).request('/')).text();
  assert.doesNotMatch(up, /Paused/, 'a model that answers its health check is online, whatever lab reported');

  assert.equal((await send(api, 'PUT', '/api/hosted/pause', { paused: false, reason: null, ref: null })).status, 200);
  const resumed = await (await createPagesApp(db, probe('offline')).request('/')).text();
  assert.match(resumed, /<strong>Offline<\/strong>/);
});

test('lab mode shows its reason on the homepage until hosting resumes', async () => {
  const db = openDb(':memory:');
  const api = createApiApp(db);
  const lab = (note: unknown) => send(api, 'PUT', '/api/hosted/pause', { paused: true, reason: 'lab', ref: null, note });
  assert.equal((await lab('x'.repeat(81))).status, 400);
  assert.equal((await lab('<b>fine-tuning</b>')).status, 200);
  const off = await (await createPagesApp(db, probe('offline')).request('/')).text();
  assert.match(off, /<strong>Chat is off:<\/strong> &lt;b&gt;fine-tuning&lt;\/b&gt;/, 'the reason is shown as text, never markup');

  assert.equal((await send(api, 'PUT', '/api/hosted/pause', { paused: true, reason: 'starting', ref: null })).status, 200);
  assert.equal(getPause(db)?.note, null, 'leaving lab mode clears its reason');
});

test('a site database from before lab mode gains the note column', () => {
  const path = join(mkdtempSync(join(tmpdir(), 'llmlab-')), 'lab.db');
  const old = new DatabaseSync(path);
  old.exec('CREATE TABLE hosted_pause (id INTEGER PRIMARY KEY CHECK (id = 1), paused INTEGER NOT NULL, reason TEXT, ref TEXT, since TEXT NOT NULL)');
  old.exec("INSERT INTO hosted_pause VALUES (1, 1, 'bench', 'm/c', '2026-12-01T00:00:00Z'); PRAGMA user_version = 2");
  old.close();
  const db = openDb(path);
  assert.equal(getPause(db)?.reason, 'bench');
  assert.equal(getPause(db)?.note, null);
});

test('a site database from before Terminal-Bench keeps its runs and takes coding runs', async () => {
  const path = join(mkdtempSync(join(tmpdir(), 'llmlab-')), 'lab.db');
  const old = openDb(path);
  await send(createApiApp(old), 'POST', '/api/ingest', bundle());
  old.exec('DROP TABLE attempts'); // all that the schema of that version lacks
  old.close();

  const db = openDb(path);
  const coding = codingBundle('a', () => true);
  assert.equal((await send(createApiApp(db), 'POST', '/api/ingest', coding)).status, 200);
  assert.equal(getRun(db, coding.run.id)?.attempts.length, 80);
  assert.equal(getRun(db, bundle().run.id)?.metrics.length, bundle().metrics.length);
});

test('the site names the hosted model, even when it runs with a config that was never published', async () => {
  const db = openDb(':memory:');
  const api = createApiApp(db);
  await send(api, 'POST', '/api/ingest', bundle());
  assert.equal((await send(api, 'PUT', '/api/hosted', { ref: '../../etc/passwd' })).status, 400);
  const home = async () => (await createPagesApp(db, probe('up')).request('/')).text();
  assert.equal((await send(api, 'PUT', '/api/hosted', { ref: 'someone-elses/model' })).status, 200);
  assert.match(await home(), /<strong>Online<\/strong><\/span>/, 'a model without a run stays unnamed');
  assert.equal((await send(api, 'PUT', '/api/hosted', { ref: `${MODEL}/chat-only` })).status, 200);
  assert.match(await home(), /<strong>Online<\/strong> · <a href="\/m\/gemma-3-4b-it-w4a16">Gemma 3 4B IT W4A16<\/a>/);
});
