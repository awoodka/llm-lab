import assert from 'node:assert/strict';
import { test } from 'node:test';
import { MODEL, QWEN_MODEL, bundle, evalsBundle, qwenBundle } from './fixtures.ts';
import { IngestBody } from '../src/contract.ts';
import { openDb } from '../src/db.ts';
import { ingest } from '../src/routes/api.ts';
import { getModel } from '../src/queries.ts';

const CONFIG = (db: ReturnType<typeof openDb>) => getModel(db, MODEL)!.configs[0];

test('a v1 speed bundle is still accepted next to v2 evals', () => {
  const db = openDb(':memory:');
  assert.equal(ingest(db, bundle(), false).status, 'created');
  assert.equal(ingest(db, evalsBundle(), false).status, 'created');
  const cfg = CONFIG(db);
  assert.ok(cfg.chat, 'speed run');
  assert.ok(cfg.evalsQuick, 'quick evals run');
  assert.equal(cfg.evalsDeep, null);
});

test('eval results keep their harness and subset details', () => {
  const db = openDb(':memory:');
  ingest(db, bundle(), false);
  ingest(db, evalsBundle(), false);
  const evals = CONFIG(db).evalsQuick!.evals;
  assert.equal(evals.length, 2);
  const a = evals.find((e) => e.task === 'bench_a')!;
  assert.equal(a.harness, 'lab');
  assert.equal(a.harness_version, '1.0.0');
  assert.equal(a.n_tasks, 100);
  assert.equal(a.subset_id, 'bench_a-v1:abc123');
  assert.equal(a.attempts_per_task, 4);
});

test('quick and deep runs are kept per tier, not one latest evals run', () => {
  const db = openDb(':memory:');
  ingest(db, bundle(), false);
  ingest(db, evalsBundle({ tier: 'quick', startedAt: '2026-09-16T02:00:00Z' }), false);
  ingest(db, evalsBundle({ tier: 'deep', startedAt: '2026-09-17T02:00:00Z' }), false);
  const cfg = CONFIG(db);
  assert.equal(cfg.evalsQuick?.tier, 'quick');
  assert.equal(cfg.evalsDeep?.tier, 'deep');
  assert.equal(cfg.evalsQuick?.evals.length, 2);
  assert.equal(cfg.evalsDeep?.evals.length, 1);
});

test('the newest run of a tier wins', () => {
  const db = openDb(':memory:');
  ingest(db, bundle(), false);
  ingest(db, evalsBundle({ startedAt: '2026-09-16T02:00:00Z' }), false);
  ingest(db, evalsBundle({
    runId: '99999999-1111-4222-8333-444444444444', sha: 'evals-quick-2', startedAt: '2026-09-18T02:00:00Z',
    scores: { bench_a: 0.31, bench_b: 0.5 },
  }), false);
  const a = CONFIG(db).evalsQuick!.evals.find((e) => e.task === 'bench_a')!;
  assert.equal(a.value, 0.31);
});

test('a throttled quick run still counts: its allowances were fixed in advance', () => {
  const db = openDb(':memory:');
  ingest(db, bundle(), false);
  ingest(db, evalsBundle({ throttled: true }), false);
  const cfg = CONFIG(db);
  assert.ok(cfg.evalsQuick, 'throttled quick run is still returned');
  assert.equal(cfg.evalsQuick?.throttled, true);
});

test('an evals run needs schema v2 and a known tier', () => {
  const noTier = { ...evalsBundle(), run: { ...evalsBundle().run, tier: null } };
  assert.equal(IngestBody.safeParse(noTier).success, false);
  const wrongTier = { ...evalsBundle(), run: { ...evalsBundle().run, tier: 'overnight' } };
  assert.equal(IngestBody.safeParse(wrongTier).success, false);
  const v1Evals = { ...evalsBundle(), schema_version: 1 };
  assert.equal(IngestBody.safeParse(v1Evals).success, false);
  assert.equal(IngestBody.safeParse(evalsBundle()).success, true);
});

test('vllm is the only engine a bundle may name', () => {
  const other = { ...bundle(), model: { ...bundle().model, engine: 'llama.cpp' } };
  assert.equal(IngestBody.safeParse(other).success, false);
});

test('each config keeps its own evals', () => {
  const db = openDb(':memory:');
  ingest(db, bundle(), false);
  ingest(db, evalsBundle(), false);
  ingest(db, qwenBundle(), false);
  ingest(db, evalsBundle({ qwen: true, configHash: 'hash-qwen', configSlug: '64k-dflash2', sha: 'evals-qwen',
                          runId: 'cccccccc-dddd-4eee-8fff-000000000000', scores: { bench_a: 0.5, bench_b: 0.6 } }), false);
  const value = (model: string) => getModel(db, model)!.configs[0].evalsQuick!.evals.find((e) => e.task === 'bench_a')!.value;
  assert.equal(value(QWEN_MODEL), 0.5);
  assert.equal(value(MODEL), 0.24);
});
