import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

export type Db = DatabaseSync;

/** Columns that came after their table. schema.sql only creates missing tables, so an older database gets them on opening. */
const ADDED_COLUMNS = [
  ['eval_results', 'harness', 'TEXT'],
  ['eval_results', 'harness_version', 'TEXT'],
  ['eval_results', 'subset_id', 'TEXT'],
  ['eval_results', 'n_tasks', 'INTEGER'],
  ['eval_results', 'attempts_per_task', 'INTEGER'],
  ['hosted', 'ref', 'TEXT'],
  ['hosted_pause', 'note', 'TEXT'],
];

/** Opens a database file, made if missing, and gives it the tables of a schema. */
export function openFile(path: string, schema: URL): Db {
  if (path !== ':memory:') mkdirSync(dirname(path), { recursive: true });
  const db = new DatabaseSync(path);
  db.exec('PRAGMA journal_mode = WAL; PRAGMA busy_timeout = 5000;');
  db.exec(readFileSync(schema, 'utf8'));
  return db;
}

export function openDb(path = process.env.DB_PATH ?? 'data/lab.db'): Db {
  const db = openFile(path, new URL('./db/schema.sql', import.meta.url));
  for (const [table, column, type] of ADDED_COLUMNS) {
    if (!db.prepare('SELECT 1 FROM pragma_table_info(?) WHERE name = ?').get(table, column)) {
      db.exec(`ALTER TABLE ${table} ADD COLUMN ${column} ${type}`);
    }
  }
  return db;
}

export function tx<T>(db: Db, fn: () => T): T {
  db.exec('BEGIN IMMEDIATE');
  try {
    const result = fn();
    db.exec('COMMIT');
    return result;
  } catch (err) {
    db.exec('ROLLBACK');
    throw err;
  }
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const entries = Object.entries(value as Record<string, unknown>)
    .filter(([, v]) => v !== undefined)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${stableStringify(v)}`).join(',')}}`;
}

export function contentHash(value: unknown): string {
  return createHash('sha256').update(stableStringify(value)).digest('hex');
}
