import { boards } from '../board.ts';
import { DASH, depthLabel, engineLabel, gb, modelUrl, num } from '../format.ts';
import { bestConfig, chatRows, type ChatRow, type Hardware, type ModelView } from '../queries.ts';
import { siteConfig } from '../site.ts';
import type { HostingView } from '../status.ts';
import { CodingBoard } from './board.tsx';
import { Chart, HardwareFooter, Layout, type ChartSpec } from './layout.tsx';
import { StatusLine } from './status.tsx';

const CODING_INTRO =
  'Each model works on its own in a Linux terminal, on tasks such as fixing code, recovering data and setting up servers. It has 15 minutes per task at most, so speed counts too.';

type Query = Record<string, string>;

const qs = (current: Query, patch: Query) => `?${new URLSearchParams({ ...current, ...patch })}`;

/** Coding first, speed alongside. */
export const BenchmarksPage = ({ models, q, view, hardware }: { models: ModelView[]; q: Query; view: HostingView; hardware: Hardware }) => {
  const { chatUrl } = siteConfig();
  const [coding] = boards(models);
  // Coding is the default view, but an empty table helps nobody: fall back until it has rows.
  const tab = q.view === 'speed' || (q.view !== 'coding' && !coding) ? 'speed' : 'coding';
  return (
    <Layout
      title="Benchmarks"
      tab="benchmarks"
      path="/benchmarks"
      description={
        tab === 'coding'
          ? 'Open-weight models on one RTX 3090, ranked by the Terminal-Bench 2.1 coding tasks they solve.'
          : 'Every model and config benchmarked on one RTX 3090, side by side: chat generation speed, time to first token, VRAM, power and tokens per joule.'
      }
      charts={tab === 'speed'}
      footer={<HardwareFooter {...hardware} />}
    >
      <section class="banner">
        <StatusLine view={view} />
        {chatUrl && <a class="button" href={chatUrl}>Open chat ↗</a>}
      </section>
      <h1>Model benchmarks</h1>
      {models.length === 0 ? (
        <section class="empty">
          <p>No published results yet.</p>
        </section>
      ) : (
        <>
          <nav class="tabs" aria-label="Benchmark view">
            <a href={qs(q, { view: 'coding' })} aria-current={tab === 'coding' ? 'page' : undefined}>Coding</a>
            <a href={qs(q, { view: 'speed' })} aria-current={tab === 'speed' ? 'page' : undefined}>Speed</a>
          </nav>
          <p class="meta">
            {tab === 'coding' ? CODING_INTRO : 'Local model performance, measured on one machine.'} <a href={tab === 'coding' ? '/methodology#terminal-bench' : '/methodology'}>How it's measured</a>
          </p>

          {tab === 'coding' ? (
            coding ? (
              <CodingBoard board={coding} href={(s) => modelUrl(s.m.slug, s.cfg.slug)} />
            ) : (
              <section class="empty">
                <p>
                  No coding results published yet. Until then, the{' '}
                  <a href={qs(q, { view: 'speed' })}>Speed tab</a> has what each model delivers.
                </p>
              </section>
            )
          ) : (
            <Speed models={models} q={q} />
          )}
        </>
      )}
    </Layout>
  );
};

const COLUMNS: { key: string; label: string; numeric?: boolean; value: (r: ChatRow) => number | string | null | undefined; show: (r: ChatRow) => string }[] = [
  { key: 'model', label: 'Model', value: (r) => r.m.name, show: (r) => r.m.name },
  { key: 'engine', label: 'Engine', value: (r) => engineLabel(r.m.engine), show: (r) => engineLabel(r.m.engine) },
  { key: 'size', label: 'Size', numeric: true, value: (r) => r.m.file_size_bytes, show: (r) => gb(r.m.file_size_bytes) },
  { key: 'config', label: 'Config', value: (r) => r.cfg.name, show: (r) => r.cfg.name },
  { key: 'ctx', label: 'Ctx', numeric: true, value: (r) => r.cfg.params.ctx as number, show: (r) => depthLabel(Number(r.cfg.params.ctx ?? 0)) },
  { key: 'chat', label: 'Chat t/s', numeric: true, value: (r) => r.ch.decode?.value, show: (r) => num(r.ch.decode?.value) },
  { key: 'ttft', label: 'TTFT ms', numeric: true, value: (r) => r.ch.ttft?.value, show: (r) => num(r.ch.ttft?.value, 0) },
  { key: 'vram', label: 'VRAM', numeric: true, value: (r) => r.ch.vram?.value, show: (r) => (r.ch.vram ? `${num(r.ch.vram.value / 1024, 1)} GB` : DASH) },
  { key: 'tokJ', label: 'Tok/J', numeric: true, value: (r) => r.ch.tokJ?.value, show: (r) => num(r.ch.tokJ?.value) },
];

/** The chat benchmark's numbers, one row per model or per config. */
const Speed = ({ models, q }: { models: ModelView[]; q: Query }) => {
  const engines = [...new Set(models.map((m) => m.engine))].sort();
  const bases = [...new Map(models.map((m) => [m.base.slug, m.base.name])).entries()].sort((a, b) => a[1].localeCompare(b[1]));
  const matches = (m: ModelView) => (!q.engine || m.engine === q.engine) && (!q.arch || m.base.arch === q.arch) && (!q.base || m.base.slug === q.base);

  const chatCol = COLUMNS.find((col) => col.key === 'chat')!;
  const sortCol = COLUMNS.find((col) => col.key === q.sort) ?? chatCol;
  const dir = q.dir === 'asc' ? 1 : q.dir === 'desc' ? -1 : sortCol.numeric ? -1 : 1;
  const compare = (col: typeof sortCol, d: number, a: ChatRow, b: ChatRow): number => {
    const va = col.value(a), vb = col.value(b);
    if (va == null || vb == null) return va == null && vb == null ? 0 : va == null ? 1 : -1;
    return (typeof va === 'number' && typeof vb === 'number' ? va - vb : String(va).localeCompare(String(vb))) * d;
  };
  const rows = chatRows(models.filter(matches))
    .filter((r) => q.all || r.cfg === bestConfig(r.m))
    .sort((a, b) => compare(sortCol, dir, a, b) || compare(chatCol, -1, a, b));

  const rowLabel = (r: ChatRow) => (q.all ? `${r.m.name} · ${r.cfg.name}` : r.m.name);
  const byChat = rows.filter((r) => r.ch.decode).sort((a, b) => b.ch.decode!.value - a.ch.decode!.value);
  const chatBar: ChartSpec = {
    type: 'bar-h', unit: 't/s', xLabel: 'tokens / second',
    categories: byChat.map((r) => `${rowLabel(r)} · ${engineLabel(r.m.engine)}`), links: byChat.map((r) => modelUrl(r.m.slug, r.cfg.slug)),
    series: [{ label: 'Chat generation', slot: 1, data: byChat.map((r) => r.ch.decode!.value), stddev: byChat.map((r) => r.ch.decode!.stddev) }],
  };

  return (
    <>
      <form class="filters" method="get">
        <label>Engine <select name="engine"><option value="">All</option>{engines.map((e) => <option value={e} selected={q.engine === e}>{engineLabel(e)}</option>)}</select></label>
        <label>Base model <select name="base"><option value="">All</option>{bases.map(([slug, name]) => <option value={slug} selected={q.base === slug}>{name}</option>)}</select></label>
        <label>Architecture <select name="arch"><option value="">All</option><option value="dense" selected={q.arch === 'dense'}>Dense</option><option value="moe" selected={q.arch === 'moe'}>MoE</option></select></label>
        <label class="check"><input type="checkbox" name="all" value="1" checked={!!q.all} /> Show every config</label>
        <input type="hidden" name="view" value="speed" />
        {q.sort && <input type="hidden" name="sort" value={q.sort} />}
        {q.dir && <input type="hidden" name="dir" value={q.dir} />}
        <button type="submit">Apply</button>
      </form>

      <p class="muted small">
        {q.all ? 'Every benchmarked config.' : 'One row per model, using its fastest config.'}{' '}
        Every number comes from the chat benchmark: the same eight real prompts sent through the server's HTTP API, one at a time.
      </p>

      <div class="table-wrap">
        <table class="data">
          <thead>
            <tr>
              {COLUMNS.map((col) => {
                const active = col.key === sortCol.key;
                const nextDir = active ? (dir === -1 ? 'asc' : 'desc') : col.numeric ? 'desc' : 'asc';
                return (
                  <th class={col.numeric ? 'num' : ''} aria-sort={active ? (dir === -1 ? 'descending' : 'ascending') : undefined}>
                    <a href={qs(q, { sort: col.key, dir: nextDir })}>{col.label}{active ? (dir === -1 ? ' ↓' : ' ↑') : ''}</a>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr>
                {COLUMNS.map((col) =>
                  col.key === 'model' ? (
                    <td>
                      <a href={modelUrl(r.m.slug, r.cfg.slug)}>{r.m.name}</a>
                      {r.cfg.chat?.throttled && <span class="tag">throttled</span>}
                      <div class="muted small">{r.m.quant} · {r.m.base.arch}</div>
                    </td>
                  ) : (
                    <td class={col.numeric ? 'num' : ''}>{col.show(r)}</td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {byChat.length > 0 && (
        <Chart id="chart-chat" title="Chat generation speed" subtitle="Decode tokens per second in the chat benchmark, default sampling. Click a bar to open the model." spec={chatBar} height={Math.max(160, byChat.length * 36 + 70)} />
      )}
    </>
  );
};
