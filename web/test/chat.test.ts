import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createApiApp, createPagesApp } from '../src/app.ts';
import { openDb } from '../src/db.ts';
import { ingest } from '../src/routes/api.ts';
import { MODEL, TOKEN, bundle, codingBundle, probe } from './fixtures.ts';

test('the site says what the chat is running, or why it is off', async () => {
  process.env.INGEST_TOKEN = TOKEN;
  const db = openDb(':memory:'), api = createApiApp(db);
  for (const b of [bundle(), codingBundle('a', (t) => t <= 30), codingBundle('b', (t, round) => t <= 20 + round)]) ingest(db, b, false);
  const put = (path: string, body: unknown) => api.request(`/api${path}`, { method: 'PUT', headers: { authorization: `Bearer ${TOKEN}`, 'content-type': 'application/json' }, body: JSON.stringify(body) });
  const says = async (state: Parameters<typeof probe>[0]) => (await createPagesApp(db, probe(state)).request('/hosting.json')).json();
  const running = { ready: true, line: 'Running on one RTX 3090.', solved: null };

  assert.deepEqual(await says('up'), { ...running, title: 'Local Inference' }, 'nobody said what is hosted');
  await put('/hosted', { ref: 'model-a/fast' });
  assert.deepEqual(await says('up'), { ...running, title: 'Model A', solved: '30 of 40 coding tasks' });
  assert.deepEqual(await says('starting'), { ready: false, title: 'Model A', line: 'Loading. This takes a few minutes.', solved: null });
  assert.deepEqual(await says('offline'), { ready: false, title: 'Chat is off', line: 'The model is not running.', solved: null });
  await put('/hosted/pause', { paused: true, reason: 'bench', ref: 'model-b/fast' });
  assert.deepEqual(await says('offline'), { ready: false, title: 'Chat is paused', line: 'The GPU is benchmarking Model B.', solved: null });
  await put('/hosted/pause', { paused: true, reason: 'lab', ref: null, note: 'training a model' });
  assert.deepEqual(await says('offline'), { ready: false, title: 'Chat is off', line: 'training a model', solved: null });

  await put('/hosted', { ref: 'model-b/other-config' });
  assert.deepEqual(await says('up'), { ...running, title: 'Model B', solved: '21.5 of 40 coding tasks' }, 'rounds that disagree');
  await put('/hosted', { ref: `${MODEL}/default` });
  assert.deepEqual(await says('up'), { ...running, title: 'Gemma 3 4B IT W4A16' }, 'no coding result yet');
  await put('/hosted', { ref: 'brand-new-model/32k' });
  assert.deepEqual(await says('up'), { ...running, title: 'brand-new-model' }, 'nothing published yet');
});
