import { timingSafeEqual } from 'node:crypto';
import type { SQLInputValue } from 'node:sqlite';
import { Hono } from 'hono';
import type { MiddlewareHandler } from 'hono';
import { HostedBody, IngestBody, PauseBody } from '../contract.ts';
import { contentHash, tx, type Db } from '../db.ts';
import { modelUrl } from '../format.ts';

class Conflict extends Error {}

function requireToken(): MiddlewareHandler {
  const expected = Buffer.from(process.env.INGEST_TOKEN ?? '');
  return async (c, next) => {
    if (expected.length === 0) return c.json({ error: 'INGEST_TOKEN not configured on server' }, 503);
    const given = Buffer.from((c.req.header('authorization') ?? '').replace(/^Bearer\s+/i, ''));
    if (given.length !== expected.length || !timingSafeEqual(given, expected)) {
      return c.json({ error: 'unauthorized' }, 401);
    }
    await next();
  };
}

type Row = Record<string, SQLInputValue>;

/** The columns are the row's keys. They come from the contract or from here, never from a request. */
const insertSql = (table: string, row: Row) =>
  `INSERT INTO ${table} (${Object.keys(row).join(', ')}) VALUES (${Object.keys(row).map((c) => `:${c}`).join(', ')})`;

export function ingest(db: Db, body: IngestBody, replace: boolean) {
  const insert = (table: string, row: Row) => db.prepare(insertSql(table, row)).run(row);
  /** Adds a row, or changes only its `update` columns when one with the same `key` is there. Returns its id either way. */
  const upsert = (table: string, key: string, row: Row, update = Object.keys(row)) =>
    db.prepare(`${insertSql(table, row)} ON CONFLICT (${key}) DO UPDATE SET ${update.map((c) => `${c} = excluded.${c}`).join(', ')} RETURNING id`).get(row)!.id;

  return tx(db, () => {
    const { telemetry, raw, status: _ok, ...run } = body.run;
    const existing = db.prepare('SELECT bundle_sha FROM runs WHERE id = ?').get(run.id);
    if (existing) {
      if (existing.bundle_sha === body.bundle_sha) return { status: 'unchanged' as const };
      if (!replace) throw new Conflict(`run ${run.id} already published with different content (use --replace)`);
      db.prepare('DELETE FROM runs WHERE id = ?').run(run.id);
    }

    const model_id = upsert('models', 'slug', { ...body.model, base_model_id: upsert('base_models', 'slug', body.base_model) });

    const { params, engine_files, ...config } = body.config;
    if (db.prepare('SELECT 1 FROM configs WHERE model_id = ? AND slug = ? AND config_hash <> ?').get(model_id, config.slug, config.config_hash)) {
      throw new Conflict(`config ${body.model.slug}/${config.slug} was published with different settings; create a new config slug`);
    }
    if (db.prepare('SELECT 1 FROM configs WHERE config_hash = ? AND model_id <> ?').get(config.config_hash, model_id)) {
      throw new Conflict(`config hash ${config.config_hash} belongs to a different model`);
    }
    const config_id = upsert('configs', 'config_hash', { ...config, model_id, params_json: JSON.stringify(params), engine_files_json: JSON.stringify(engine_files) }, ['name', 'notes', 'launch_command']);

    const hardware_id = upsert('hardware_snapshots', 'hash', { ...body.hardware, hash: contentHash(body.hardware) }, ['hash']);

    const { extra, ...build } = body.engine_build;
    // bench_build_commit etc. are per-run observations, not build identity
    const engine_build_id = upsert('engine_builds', 'hash', { ...build, extra_json: JSON.stringify(extra), hash: contentHash({ ...build, dirty: extra.dirty ?? false }) }, ['hash']);

    insert('runs', {
      ...run, throttled: Number(run.throttled), config_id, hardware_id, engine_build_id,
      telemetry_json: JSON.stringify(telemetry), raw_json: JSON.stringify(raw), bundle_sha: body.bundle_sha,
    });
    for (const { samples, ...metric } of body.metrics) insert('metrics', { run_id: run.id, ...metric, samples_json: samples && JSON.stringify(samples) });
    for (const result of body.eval_results) insert('eval_results', { run_id: run.id, ...result });
    for (const a of body.attempts) insert('attempts', { run_id: run.id, ...a, passed: Number(a.passed), timed_out: Number(a.timed_out) });
    return { status: 'created' as const };
  });
}

export function apiRoutes(db: Db) {
  const api = new Hono();
  api.use('*', requireToken());

  api.post('/ingest', async (c) => {
    const parsed = IngestBody.safeParse(await c.req.json().catch(() => null));
    if (!parsed.success) return c.json({ error: 'invalid bundle', issues: parsed.error.issues.slice(0, 20) }, 400);
    try {
      const result = ingest(db, parsed.data, c.req.query('replace') === '1');
      return c.json({ ...result, run_id: parsed.data.run.id, url: modelUrl(parsed.data.model.slug, parsed.data.config.slug) });
    } catch (err) {
      if (err instanceof Conflict) return c.json({ error: err.message }, 409);
      throw err;
    }
  });

  api.delete('/runs/:id', (c) => {
    const res = db.prepare('DELETE FROM runs WHERE id = ?').run(c.req.param('id'));
    return res.changes ? c.json({ deleted: true }) : c.json({ error: 'not found' }, 404);
  });

  api.put('/hosted', async (c) => {
    const parsed = HostedBody.safeParse(await c.req.json().catch(() => null));
    if (!parsed.success) return c.json({ error: 'invalid body' }, 400);
    db.prepare(
      `INSERT INTO hosted (id, config_hash, since) VALUES (1, ?, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
       ON CONFLICT (id) DO UPDATE SET config_hash = excluded.config_hash, since = excluded.since`,
    ).run(parsed.data.config_hash);
    return c.json({ ok: true });
  });

  api.put('/hosted/pause', async (c) => {
    const parsed = PauseBody.safeParse(await c.req.json().catch(() => null));
    if (!parsed.success) return c.json({ error: 'invalid body', issues: parsed.error.issues.slice(0, 5) }, 400);
    const { paused, reason, ref, note } = parsed.data;
    db.prepare(
      `INSERT INTO hosted_pause (id, paused, reason, ref, note, since) VALUES (1, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
       ON CONFLICT (id) DO UPDATE SET paused = excluded.paused, reason = excluded.reason, ref = excluded.ref, note = excluded.note,
         since = excluded.since`,
    ).run(paused ? 1 : 0, reason, ref, note);
    return c.json({ ok: true });
  });

  return api;
}
