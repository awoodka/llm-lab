import assert from 'node:assert/strict';
import { test } from 'node:test';
import { MODEL, QWEN_MODEL, bundle, qwenBundle } from './fixtures.ts';
import { openDb } from '../src/db.ts';
import { ingest } from '../src/routes/api.ts';
import { bestConfig, chatHeadline, getModel, getModels, siteSummary } from '../src/queries.ts';

test('ingest is idempotent and guards changed content', () => {
  const db = openDb(':memory:');
  assert.equal(ingest(db, bundle(), false).status, 'created');
  assert.equal(ingest(db, bundle(), false).status, 'unchanged');
  assert.throws(() => ingest(db, bundle({ sha: 'sha-2' }), false), /different content/);
  assert.equal(ingest(db, bundle({ sha: 'sha-2' }), true).status, 'created');
  assert.equal((db.prepare('SELECT COUNT(*) AS n FROM metrics').get() as { n: number }).n, bundle().metrics.length);
});

test('a config slug cannot be republished with different settings', () => {
  const db = openDb(':memory:');
  ingest(db, bundle(), false);
  assert.throws(
    () => ingest(db, bundle({ runId: '5f7c1f0e-8a3b-4c56-9d2e-0a1b2c3d4e5f', configHash: 'hash-b', ctx: 32768 }), false),
    /different settings/,
  );
});

test('queries expose models, configs and chat-benchmark headline metrics', () => {
  const db = openDb(':memory:');
  ingest(db, bundle(), false);
  assert.equal(getModels(db).length, 1);
  const cfg = getModel(db, MODEL)!.configs[0];
  assert.equal(cfg.chat?.id, '4f7c1f0e-8a3b-4c56-9d2e-0a1b2c3d4e5f');
  const ch = chatHeadline(cfg);
  assert.equal(ch.decode?.value, 175.9);
  assert.equal(ch.decode?.method, 'http-sampled');
  assert.equal(ch.greedy?.value, 177.2);
  assert.equal(ch.vram?.method, 'http');
});

test('the site summary picks the fastest and most efficient chat configs', () => {
  const db = openDb(':memory:');
  ingest(db, bundle(), false);
  ingest(db, qwenBundle(), false);
  const models = getModels(db);
  assert.equal(models.length, 2);
  const qwen = models.find((m) => m.slug === QWEN_MODEL)!;
  assert.equal(chatHeadline(bestConfig(qwen)!).ttft?.value, 169);
  const summary = siteSummary(models);
  assert.equal(summary.fastestChat?.m.slug, MODEL);
  assert.equal(summary.efficient?.metric.method, 'http-sampled');
  assert.equal(summary.models, 2);
  assert.equal(summary.configs, 2);
});
