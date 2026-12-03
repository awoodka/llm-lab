import { Hono, type Context } from 'hono';
import type { Db } from '../db.ts';
import { DASH, date, depthLabel, engineLabel, gb, methodLabel, num } from '../format.ts';
import {
  CHAT_COHORTS, HEADLINE_PROMPT_TOKENS, benchmarkKeys, bestConfig, hasEvery, chatHeadline, getHardware, getHosted, getModel, getModels,
  getPause, getRun, hasSpeed, pick, scoredConfigs, siteSummary,
  type ChatHeadline, type ConfigView, type EvalRow, type MetricRow, type ModelView, type RunSummary, type ScoredConfig,
} from '../queries.ts';
import { rank } from '../scoring.ts';
import { siteConfig } from '../site.ts';
import { hostingView, type ProbeFn } from '../status.ts';
import { Chart, HardwareFooter, Layout, Tile, type ChartSpec } from '../views/layout.tsx';
import { Methodology } from '../views/methodology.tsx';
import { StatusLine } from '../views/status.tsx';

const INTRO =
  "Local Inference is my lab for running open-weight language models on a single RTX 3090. I tune each model's settings, then rank them on capability benchmarks. Speed counts here because it buys thinking time, not because a quick answer is worth more: every answer has to finish inside a token allowance taken from that config's own measured speed. Every number comes from a scripted, hash-locked config, so results are reproducible.";

type Row = { m: ModelView; cfg: ConfigView; ch: ChatHeadline };

const toRow = (m: ModelView, cfg: ConfigView): Row => ({ m, cfg, ch: chatHeadline(cfg) });

const COLUMNS: { key: string; label: string; numeric?: boolean; value: (r: Row) => number | string | null | undefined; show: (r: Row) => string }[] = [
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

/** How a run was measured, for history tables and run pages. */
function runKind(r: Pick<RunSummary, 'kind' | 'tier'>): string {
  if (r.kind === 'speed') return 'chat benchmark';
  return `${r.kind}${r.tier ? ` (${r.tier})` : ''}`;
}

const sd = (m?: MetricRow) => (m?.stddev != null ? `± ${num(m.stddev)}` : undefined);

function modelUrl(m: ModelView, cfg?: ConfigView) {
  return `/m/${encodeURIComponent(m.slug)}${cfg ? `?c=${encodeURIComponent(cfg.slug)}` : ''}`;
}

function qs(current: Record<string, string>, patch: Record<string, string | undefined>) {
  const p = new URLSearchParams({ ...current });
  for (const [k, v] of Object.entries(patch)) (v === undefined || v === '' ? p.delete(k) : p.set(k, v));
  const s = p.toString();
  return s ? `?${s}` : '?';
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;

const CAPABILITY_INTRO =
  'Every config ranked on one RTX 3090 by the mean of its capability benchmarks. Answers must finish within a thinking allowance taken from each config\u2019s own measured speed, so faster configs get more room to reason.';

function allowanceText(tokens: number | null, capped: boolean): string {
  if (tokens == null) return DASH;
  const text = tokens < 1000 ? `${num(tokens, 0)} tokens` : `${num(tokens / 1000, 1)}k tokens`;
  return capped ? `${text} (context limit)` : text;
}

type BoardRow = { s: ScoredConfig; rankLabel: string; tieNote?: string };
type BoardGroup = { title: string; rows: BoardRow[] };

/** Configs with every benchmark are ranked; the rest follow, sorted by the mean of what they have. */
function boardGroups(scored: ScoredConfig[], benchmarks: string[]): BoardGroup[] {
  const shown = scored.filter((s) => s.score);
  const complete = (s: ScoredConfig) => hasEvery(s, benchmarks);
  const ranked = rank(shown.filter(complete).map((s) => ({ ...s, name: s.m.name, score: s.score! })));
  const unranked = shown.filter((s) => !complete(s)).sort((a, b) => b.score!.value - a.score!.value);
  return [
    {
      title: 'Ranked \u00b7 every benchmark',
      rows: ranked.map((r) => ({
        s: r,
        rankLabel: r.rankLabel,
        tieNote: r.tiedWith.length ? `Too close to call with ${r.tiedWith.join(' and ')}: the scores are within one combined standard error.` : undefined,
      })),
    },
    { title: 'Not ranked yet \u00b7 missing benchmarks', rows: unranked.map((s) => ({ s, rankLabel: '\u2013' })) },
  ].filter((g) => g.rows.length > 0);
}

/** Branded 404, registered on the top-level pages app (see app.ts). */
export function notFoundPage(c: Context) {
  return c.html(
    <Layout title="Not found" tab="home" path={c.req.path}>
      <h1>Not found</h1>
      <p><a href="/">Homepage</a> · <a href="/benchmarks">All benchmarks</a></p>
    </Layout>,
    404,
  );
}

export function pageRoutes(db: Db, probe: ProbeFn) {
  const app = new Hono();
  const hosting = async () => hostingView(await probe(), getHosted(db), getPause(db));

  // -- homepage: intro, headline numbers, chat and benchmarks entries -------------------
  app.get('/', async (c) => {
    const models = getModels(db);
    const summary = siteSummary(models);
    const view = await hosting();
    const { chatUrl } = siteConfig();
    const modelLink = (x?: { m: ModelView; cfg: ConfigView }) => x && <a href={modelUrl(x.m, x.cfg)}>{x.m.name}</a>;
    const withEngine = (x: { m: ModelView; cfg: ConfigView }) => <>{modelLink(x)} · {engineLabel(x.m.engine)}</>;
    const lead = summary.fastestChat;

    // Capability leads once a config has every benchmark; until then the speed tiles stand.
    const scored = scoredConfigs(models);
    const benchmarks = benchmarkKeys(scored);
    const bestScore = scored
      .filter((s) => s.score && hasEvery(s, benchmarks))
      .sort((a, b) => b.score!.value - a.score!.value)[0];

    return c.html(
      <Layout title="Local Inference · open-weight LLMs on one RTX 3090" tab="home" path="/" footer={<HardwareFooter {...getHardware(db)} />}>
        <section class="intro">
          <h1>Local Inference</h1>
          <p class="lead">{INTRO}</p>
          <p><a href="/methodology">How it's measured →</a></p>
        </section>

        {bestScore ? (
          <section class="tiles" aria-label="Headline results">
            <Tile
              label="Best score"
              value={num(bestScore.score!.value, 1)}
              unit={`\u00b1 ${num(bestScore.score!.stderr, 1)}`}
              note={modelLink(bestScore)}
            />
          </section>
        ) : lead ? (
          <section class="tiles" aria-label="Headline results">
            <Tile label="Fastest chat generation" value={num(lead.metric.value)} unit="t/s" note={withEngine(lead)} />
            {summary.efficient && (
              <Tile label="Best chat efficiency" value={num(summary.efficient.metric.value)} unit="tok/J" note={withEngine(summary.efficient)} />
            )}
            <Tile label="Benchmarked" value={String(summary.models)} unit={summary.models === 1 ? 'model' : 'models'} note={plural(summary.configs, 'config')} />
          </section>
        ) : (
          <section class="empty"><p>No published results yet.</p></section>
        )}

        <section class="cards">
          <article class="card">
            <h2>Chat</h2>
            <p>Talk to the model this machine is hosting right now, running entirely on the RTX 3090.</p>
            <StatusLine view={view} />
            <p class="muted small">Private: sign-in required.</p>
            {chatUrl && <a class="button primary" href={chatUrl}>Open chat ↗</a>}
          </article>
          <article class="card">
            <h2>Benchmarks</h2>
            <p>Every model and config ranked on capability benchmarks, and the speed behind that ranking: chat generation, VRAM, power and efficiency, with the exact launch command for each.</p>
            <a class="button primary" href="/benchmarks">View benchmarks →</a>
          </article>
        </section>
      </Layout>,
    );
  });

  // -- status.json: alexwoodka.com reads the lead speed at build time for its footer -----
  app.get('/status.json', (c) => {
    const lead = siteSummary(getModels(db)).fastestChat;
    return lead ? c.json({ decode_tok_s: lead.metric.value }) : c.notFound();
  });

  // -- benchmarks: capability first, speed alongside --------------------------------------
  app.get('/benchmarks', async (c) => {
    const q = c.req.query();
    const models = getModels(db);
    const view = await hosting();
    const { chatUrl } = siteConfig();
    const engines = [...new Set(models.map((m) => m.engine))].sort();
    const bases = [...new Map(models.map((m) => [m.base.slug, m.base.name])).entries()].sort((a, b) => a[1].localeCompare(b[1]));
    const matches = (m: ModelView) => (!q.engine || m.engine === q.engine) && (!q.arch || m.base.arch === q.arch) && (!q.base || m.base.slug === q.base);

    const scored = scoredConfigs(models).filter((s) => matches(s.m));
    const benchmarks = benchmarkKeys(scored);
    const groups = boardGroups(scored, benchmarks);
    const speedOnly = models.filter(matches).flatMap((m) => m.configs).filter((cfg) => hasSpeed(cfg) && !cfg.evalsQuick && !cfg.evalsDeep).length;
    // Capability is the default view, but an empty table helps nobody: fall back until it has rows.
    const tab = q.view === 'speed' || (q.view !== 'capability' && groups.length === 0) ? 'speed' : 'capability';

    let rows: Row[] = q.all
      ? models.flatMap((m) => m.configs.filter(hasSpeed).map((cfg) => toRow(m, cfg)))
      : models.flatMap((m) => {
          const cfg = bestConfig(m);
          return cfg && hasSpeed(cfg) ? [toRow(m, cfg)] : [];
        });
    rows = rows.filter((r) => matches(r.m));

    const sortCol = COLUMNS.find((col) => col.key === q.sort) ?? COLUMNS.find((col) => col.key === 'chat')!;
    const dir = q.dir === 'asc' ? 1 : q.dir === 'desc' ? -1 : sortCol.numeric ? -1 : 1;
    const chatCol = COLUMNS.find((col) => col.key === 'chat')!;
    const compare = (col: typeof sortCol, d: number, a: Row, b: Row): number => {
      const va = col.value(a), vb = col.value(b);
      if (va == null || vb == null) return va == null && vb == null ? 0 : va == null ? 1 : -1;
      return (typeof va === 'number' && typeof vb === 'number' ? va - vb : String(va).localeCompare(String(vb))) * d;
    };
    rows.sort((a, b) => compare(sortCol, dir, a, b) || compare(chatCol, -1, a, b));

    const rowLabel = (r: Row) => (q.all ? `${r.m.name} · ${r.cfg.name}` : r.m.name);
    const byChat = rows.filter((r) => r.ch.decode).sort((a, b) => b.ch.decode!.value - a.ch.decode!.value);
    const chatBar: ChartSpec = {
      type: 'bar-h', unit: 't/s', xLabel: 'tokens / second',
      categories: byChat.map((r) => `${rowLabel(r)} · ${engineLabel(r.m.engine)}`), links: byChat.map((r) => modelUrl(r.m, r.cfg)),
      series: [{ label: 'Chat generation', slot: 1, data: byChat.map((r) => r.ch.decode!.value), stddev: byChat.map((r) => r.ch.decode!.stddev) }],
    };
    return c.html(
      <Layout
        title="Benchmarks"
        tab="benchmarks"
        path="/benchmarks"
        description={
          tab === 'capability'
            ? 'Open-weight models ranked on capability benchmarks on one RTX 3090, each answered inside a thinking allowance earned from the config’s own measured speed.'
            : 'Every model and config benchmarked on one RTX 3090, side by side: chat generation speed, time to first token, VRAM, power and tokens per joule.'
        }
        charts={tab === 'speed'}
        footer={<HardwareFooter {...getHardware(db)} />}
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
              <a href={qs(q, { view: 'capability' })} aria-current={tab === 'capability' ? 'page' : undefined}>Capability</a>
              <a href={qs(q, { view: 'speed' })} aria-current={tab === 'speed' ? 'page' : undefined}>Speed</a>
            </nav>
            <p class="meta">
              {tab === 'capability' ? CAPABILITY_INTRO : 'Local model performance, measured on one machine.'} <a href="/methodology">How it's measured</a>
            </p>

            <form class="filters" method="get">
              <label>Engine <select name="engine"><option value="">All</option>{engines.map((e) => <option value={e} selected={q.engine === e}>{engineLabel(e)}</option>)}</select></label>
              <label>Base model <select name="base"><option value="">All</option>{bases.map(([slug, name]) => <option value={slug} selected={q.base === slug}>{name}</option>)}</select></label>
              <label>Architecture <select name="arch"><option value="">All</option><option value="dense" selected={q.arch === 'dense'}>Dense</option><option value="moe" selected={q.arch === 'moe'}>MoE</option></select></label>
              {tab === 'speed'
                ? <label class="check"><input type="checkbox" name="all" value="1" checked={!!q.all} /> Show every config</label>
                : q.all && <input type="hidden" name="all" value={q.all} />}
              <input type="hidden" name="view" value={tab} />
              {q.sort && <input type="hidden" name="sort" value={q.sort} />}
              {q.dir && <input type="hidden" name="dir" value={q.dir} />}
              <button type="submit">Apply</button>
            </form>

            {tab === 'capability' ? (
              groups.length === 0 ? (
                <section class="empty">
                  <p>
                    No capability evals published yet. Until then, the{' '}
                    <a href={qs(q, { view: 'speed' })}>Speed tab</a> has what each one delivers.
                  </p>
                </section>
              ) : (
                <>
                  <h2>Capability benchmarks</h2>
                  <p class="meta">Percent of tasks solved. The score carries ± one standard error, and rows sharing a rank are too close to call.</p>
                  <CapabilityTable groups={groups} benchmarks={benchmarks} />
                  {speedOnly > 0 && (
                    <p class="muted small">
                      {plural(speedOnly, 'config')} {speedOnly === 1 ? 'has' : 'have'} speed numbers but no capability evals yet; they are on the{' '}
                      <a href={qs(q, { view: 'speed' })}>Speed tab</a>.
                    </p>
                  )}

                  <section class="notes">
                    <h2>How the score works</h2>
                    <ul>
                      <li><strong>Score</strong> = the mean of a config's benchmark results. Only configs with every benchmark are ranked.</li>
                      <li><strong>Thinking allowance</strong> = (time limit − time to read the prompt) × generation speed at that depth, capped by the config's context. The table shows it for an 8k-token prompt in a 5-minute task. An answer that doesn't finish inside it counts as wrong.</li>
                      <li><strong>Too close to call</strong>: scores within one combined standard error of each other share a rank, shown as "=2".</li>
                    </ul>
                  </section>
                </>
              )
            ) : (
              <>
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
                                <a href={modelUrl(r.m, r.cfg)}>{r.m.name}</a>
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
            )}
          </>
        )}
      </Layout>,
    );
  });

  // -- methodology -------------------------------------------------------------------------
  app.get('/methodology', (c) =>
    c.html(
      <Layout
        title="How it's measured"
        tab="benchmarks"
        path="/methodology"
        description="How Local Inference benchmarks models on one RTX 3090: the chat benchmark, explicit engine flags, GPU telemetry, power and efficiency, throttling and limits."
      >
        <Methodology {...getHardware(db)} />
      </Layout>,
    ),
  );

  // -- model page: switch between configs --------------------------------------
  app.get('/m/:slug', (c) => {
    const model = getModel(db, c.req.param('slug'));
    if (!model) return c.notFound();
    const scored = scoredConfigs([model]);
    const benchmarks = benchmarkKeys(scoredConfigs(getModels(db)));
    const topRanked = scored
      .filter((s) => s.score && hasEvery(s, benchmarks))
      .sort((a, b) => b.score!.value - a.score!.value)[0];
    const cfg = model.configs.find((x) => x.slug === c.req.query('c')) ?? topRanked?.cfg ?? bestConfig(model) ?? model.configs[0];
    if (!cfg) return c.notFound();
    const ch = chatHeadline(cfg);

    const paramKeys = [...new Set(model.configs.flatMap((x) => Object.keys(x.params)))];
    const differs = (k: string) => new Set(model.configs.map((x) => JSON.stringify(x.params[k] ?? null))).size > 1;
    const showVal = (v: unknown) => (v == null ? DASH : typeof v === 'object' ? JSON.stringify(v) : String(v));

    const teleChart = (run: RunSummary, field: string, label: string, unit: string): ChartSpec => ({
      type: 'line', unit, xLabel: 'seconds into run', yLabel: label,
      series: [{ label, slot: 1, data: run.telemetry.map((s) => ({ x: s.t, y: field === 'vram_mb' ? s[field] / 1024 : s[field] })) }],
    });
    const teleCharts = (run: RunSummary, prefix: string) =>
      run.telemetry.length > 1 && (
        <div class="grid-2">
          <Chart id={`${prefix}-power`} title="GPU power during the run" spec={teleChart(run, 'power_w', 'GPU power', 'W')} height={200} />
          <Chart id={`${prefix}-vram`} title="VRAM during the run" spec={teleChart(run, 'vram_mb', 'VRAM', 'GB')} height={200} />
        </div>
      );

    // Every config of the same base model with a chat benchmark, on any engine: the like-for-like comparison.
    const sameBase = getModels(db)
      .filter((m) => m.base.slug === model.base.slug)
      .flatMap((m) => m.configs.map((x) => ({ m, x, ch: chatHeadline(x) })))
      .filter((r) => r.ch.decode)
      .sort((a, b) => b.ch.decode!.value - a.ch.decode!.value);
    const engineChart: ChartSpec = {
      type: 'bar-h', unit: 't/s', xLabel: 'decode tokens / second',
      categories: sameBase.map((r) => `${r.m.name} · ${r.x.name} · ${engineLabel(r.m.engine)}`),
      links: sameBase.map((r) => modelUrl(r.m, r.x)),
      series: CHAT_COHORTS.map((method, i) => {
        const pts = sameBase.map((r) => pick(r.x.chat, 'decode_tps', { method }));
        return { label: methodLabel(method), slot: i + 1, data: pts.map((p) => p?.value ?? null), stddev: pts.map((p) => p?.stddev ?? null) };
      }),
    };
    const anyAccept = CHAT_COHORTS.some((method) => pick(cfg.chat, 'spec_accept_len', { method }));

    return c.html(
      <Layout
        title={model.name}
        tab="benchmarks"
        path={modelUrl(model, cfg)}
        description={`${model.name} (${cfg.name}, ${engineLabel(model.engine)}) on a single RTX 3090: ${num(ch.decode?.value)} t/s chat generation. Launch command, settings, chat benchmark, power and efficiency.`}
        charts
        footer={<HardwareFooter {...getHardware(db)} />}
      >
        <p class="crumb"><a href="/benchmarks">← All models</a></p>
        <h1>{model.name}</h1>
        <p class="meta">
          {model.base.name} · {model.base.arch === 'moe' ? `MoE ${num(model.base.params_b, 1)}B (${num(model.base.active_params_b, 1)}B active)` : model.base.params_b ? `${num(model.base.params_b, 1)}B dense` : 'dense'} ·{' '}
          {engineLabel(model.engine)} · {model.format.toUpperCase()} {model.quant} · {gb(model.file_size_bytes)}
          {model.source_repo && (
            <> · <a href={`https://huggingface.co/${model.source_repo}`}>{model.source_repo}</a>{model.source_revision && <span class="muted"> @{model.source_revision.slice(0, 7)}</span>}</>
          )}
        </p>
        {model.notes && <p>{model.notes}</p>}

        <nav class="tabs" aria-label="Benchmarked settings">
          {model.configs.map((x) => (
            <a href={`?c=${encodeURIComponent(x.slug)}`} aria-current={x.id === cfg.id ? 'page' : undefined}>{x.name}</a>
          ))}
        </nav>

        {cfg.chat && (
          <section class="tiles">
            <Tile label="Chat generation" value={num(ch.decode?.value)} unit="t/s" note={['default sampling', sd(ch.decode)].filter(Boolean).join(' ')} />
            <Tile label="Chat generation, greedy" value={num(ch.greedy?.value)} unit="t/s" note={sd(ch.greedy)} />
            <Tile label="Time to first token" value={num(ch.ttft?.value, 0)} unit="ms" />
            <Tile label="Peak VRAM" value={ch.vram ? num(ch.vram.value / 1024, 1) : DASH} unit="GB" note={ch.vram ? 'preallocated at startup' : undefined} />
            <Tile label="GPU power while generating" value={num(ch.watts?.value)} unit="W" />
            <Tile label="Energy efficiency" value={num(ch.tokJ?.value)} unit="tok/J" note="chat benchmark" />
          </section>
        )}
        {cfg.chat?.throttled && <p class="warn">⚠ A speed run hit thermal or power-brake throttling; its numbers may be low.</p>}

        <section>
          <h2>Settings</h2>
          {cfg.notes && <p>{cfg.notes}</p>}
          <div class="launch">
            <pre id="launch-cmd">{cfg.launch_command}</pre>
            <button type="button" data-copy="launch-cmd">Copy</button>
          </div>
          <div class="table-wrap">
            <table class="data params">
              <thead><tr><th>Setting</th><th>Value</th></tr></thead>
              <tbody>
                {paramKeys.map((k) => (
                  <tr class={differs(k) ? 'diff' : ''}>
                    <td><code>{k}</code></td>
                    <td>{showVal(cfg.params[k])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {model.configs.length > 1 && <p class="muted small">Highlighted rows differ between this model's configs.</p>}
        </section>

        {cfg.chat && (
          <section>
            <h2>Chat benchmark</h2>
            <p class="muted small">
              Eight real chat prompts sent through the server's HTTP API, one at a time, up to 1,024 tokens each, thinking off.{' '}
              <a href="/methodology#chat-benchmark">How it's measured</a>
            </p>
            <div class="table-wrap">
              <table class="data">
                <thead>
                  <tr>
                    <th>Sampling</th><th class="num">Decode t/s</th><th class="num">± sd</th><th class="num">TPOT ms</th><th class="num">TTFT ms</th>
                    <th class="num">Prefill t/s</th><th class="num">End-to-end t/s</th><th class="num">Output tokens</th><th class="num">GPU W</th><th class="num">Tok/J</th>
                    {anyAccept && <th class="num">Accepted / step</th>}
                  </tr>
                </thead>
                <tbody>
                  {CHAT_COHORTS.filter((method) => pick(cfg.chat, 'decode_tps', { method })).map((method) => {
                    const m = (key: string) => pick(cfg.chat, key, { method });
                    const decode = m('decode_tps');
                    return (
                      <tr>
                        <td>{methodLabel(method)}{decode?.n ? <span class="muted small"> · {decode.n} prompts</span> : ''}</td>
                        <td class="num">{num(decode?.value)}</td>
                        <td class="num">{num(decode?.stddev)}</td>
                        <td class="num">{num(m('tpot_ms')?.value)}</td>
                        <td class="num">{num(m('ttft_ms')?.value, 0)}</td>
                        <td class="num">{num(m('prefill_tps')?.value, 0)}</td>
                        <td class="num">{num(m('e2e_tps')?.value)}</td>
                        <td class="num">{num(m('out_tokens_mean')?.value, 0)}</td>
                        <td class="num">{num(m('gpu_w_avg')?.value, 0)}</td>
                        <td class="num">{num(m('tokens_per_joule')?.value)}</td>
                        {anyAccept && <td class="num">{num(m('spec_accept_len')?.value)}</td>}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p class="muted small">
              Load time {ch.load ? `${num(ch.load.value, 0)} s` : DASH} · Peak VRAM {ch.vram ? `${num(ch.vram.value / 1024, 1)} GB` : DASH}
              {ch.vram ? ' (preallocated: vLLM reserves its KV-cache pool at startup)' : ''} · Peak RAM{' '}
              {ch.ram ? `${num(ch.ram.value / 1024, 1)} GB` : DASH} · <a href={`/runs/${cfg.chat.id}`}>Run of {date(cfg.chat.started_at)}</a>
            </p>
            {sameBase.length > 1 && (
              <Chart
                id="chart-chat-engines"
                title={`Chat generation, every ${model.base.name} config`}
                subtitle="Same prompts and settings on every engine. Click a bar to open that config."
                spec={engineChart}
                height={Math.max(180, sameBase.length * 56 + 80)}
              />
            )}
            {teleCharts(cfg.chat, 'chart-chat')}
          </section>
        )}

        <section>
          <h2>Quality</h2>
          {cfg.quality ? (
            <MetricTable metrics={cfg.quality.metrics} />
          ) : (
            <p class="muted">Not measured yet: perplexity and KL-divergence against a reference quant.</p>
          )}
        </section>

        <section>
          <h2>Capability</h2>
          <Capability cfg={cfg} scored={scored.find((s) => s.cfg.id === cfg.id)} />
        </section>

        <section>
          <h2>Run history</h2>
          <div class="table-wrap">
            <table class="data">
              <thead><tr><th>Date</th><th>Kind</th><th>Engine build</th><th>Driver</th><th class="num">Duration</th><th>Flags</th></tr></thead>
              <tbody>
                {cfg.history.map((r) => (
                  <tr>
                    <td><a href={`/runs/${r.id}`}>{date(r.started_at)}</a></td>
                    <td>{runKind(r)}</td>
                    <td><code>{r.engine}@{r.commit_sha ?? '?'}</code></td>
                    <td>{r.driver}</td>
                    <td class="num">{r.duration_s != null ? `${num(r.duration_s / 60, 1)} min` : DASH}</td>
                    <td>{r.throttled ? 'throttled' : ''}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </Layout>,
    );
  });

  // -- run audit page ------------------------------------------------------------
  app.get('/runs/:id', (c) => {
    const run = getRun(db, c.req.param('id'));
    if (!run) return c.notFound();
    return c.html(
      <Layout title={`Run ${run.id.slice(0, 8)}`} tab="benchmarks" path={`/runs/${run.id}`} description={`Raw published record of a ${run.kind} run of ${run.model_name} (${run.config_name}).`}>
        <p class="crumb"><a href={`/m/${run.model_slug}?c=${run.config_slug}`}>← {run.model_name} · {run.config_name}</a></p>
        <h1>Run {run.id.slice(0, 8)}</h1>
        <div class="table-wrap">
          <table class="data params">
            <tbody>
              <tr><td>Kind</td><td>{runKind(run)}</td></tr>
              <tr><td>Started</td><td>{date(run.started_at)} UTC</td></tr>
              <tr><td>Duration</td><td>{run.duration_s != null ? `${num(run.duration_s, 0)} s` : DASH}</td></tr>
              <tr><td>Engine</td><td><code>{run.engine}@{run.commit_sha}</code> (build {run.engine_version ?? '?'})</td></tr>
              <tr><td>Driver</td><td>{run.driver}</td></tr>
              <tr><td>Throttled</td><td>{run.throttled ? 'yes' : 'no'}</td></tr>
              <tr><td>Command</td><td><code>{run.cli_args}</code></td></tr>
              <tr><td>Lab version</td><td><code>{run.lab_version}</code></td></tr>
            </tbody>
          </table>
        </div>
        <h2>Metrics</h2>
        <MetricTable metrics={run.metrics} />
        {run.evals.length > 0 && (
          <>
            <h2>Eval results</h2>
            <EvalTable evals={run.evals} />
          </>
        )}
        <h2>Raw</h2>
        <pre class="raw">{JSON.stringify(run.raw, null, 2)}</pre>
      </Layout>,
    );
  });

  return app;
}

const MetricTable = (props: { metrics: { key: string; method: string; n_prompt: number; n_gen: number; depth: number; value: number; stddev: number | null; n: number | null; unit: string }[] }) => (
  <div class="table-wrap">
    <table class="data">
      <thead><tr><th>Metric</th><th>Method</th><th class="num">Prompt</th><th class="num">Gen</th><th class="num">Depth</th><th class="num">Value</th><th class="num">± sd</th><th>Unit</th></tr></thead>
      <tbody>
        {props.metrics.map((m) => (
          <tr>
            <td><code>{m.key}</code></td>
            <td>{methodLabel(m.method)}</td>
            <td class="num">{m.n_prompt || DASH}</td>
            <td class="num">{m.n_gen || DASH}</td>
            <td class="num">{depthLabel(m.depth)}</td>
            <td class="num">{num(m.value)}</td>
            <td class="num">{num(m.stddev)}</td>
            <td>{m.unit}</td>
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);

/** Every ranked and unranked config, one column per benchmark. */
const CapabilityTable = (props: { groups: BoardGroup[]; benchmarks: string[] }) => (
  <div class="table-wrap">
    <table class="data">
      <thead>
        <tr>
          <th class="num">#</th>
          <th>Model · config</th>
          <th class="num">Score</th>
          {props.benchmarks.map((key, i) => <th class={i === 0 ? 'num grp-start' : 'num'}>{key}</th>)}
          <th class="num grp-start">Chat t/s</th>
          <th class="num">Thinking allowance</th>
        </tr>
      </thead>
      <tbody>
        {props.groups.map((g) => (
          <>
            <tr class="group-row"><td colspan={props.benchmarks.length + 5}>{g.title}</td></tr>
            {g.rows.map(({ s, rankLabel, tieNote }) => (
              <tr>
                <td class="num rank" title={tieNote}>{rankLabel}</td>
                <td>
                  <div class="model-name">
                    <a href={modelUrl(s.m, s.cfg)}>{s.m.name}</a>
                    {s.throttled && <span class="tag">throttled</span>}
                  </div>
                  <div class="muted small">{s.cfg.name}</div>
                </td>
                <td class="num">{num(s.score!.value, 1)}<span class="muted small"> ± {num(s.score!.stderr, 1)}</span></td>
                {props.benchmarks.map((key, i) => {
                  const v = s.scores[key];
                  return (
                    <td class={`num${i === 0 ? ' grp-start' : ''}${v ? '' : ' muted'}`} title={v ? undefined : 'Not run yet'}>
                      {v ? num(v.value, 1) : DASH}
                    </td>
                  );
                })}
                <td class="num grp-start">{s.speed ? num(s.speed.value) : DASH}</td>
                <td class="num">{allowanceText(s.allowance, s.allowanceCapped)}</td>
              </tr>
            ))}
          </>
        ))}
      </tbody>
    </table>
  </div>
);

/** One config's capability: the score it earns, and every benchmark behind it. */
const Capability = (props: { cfg: ConfigView; scored?: ScoredConfig }) => {
  const s = props.scored;
  if (!s) return <p class="muted">Not measured yet.</p>;
  const results = [props.cfg.evalsQuick, props.cfg.evalsDeep].flatMap((run) => (run ? run.evals.map((e) => ({ run, e })) : []));
  return (
    <>
      <section class="tiles">
        <Tile label="Score" value={s.score ? num(s.score.value, 1) : DASH} unit={s.score ? `± ${num(s.score.stderr, 1)}` : undefined} />
        <Tile
          label="Thinking allowance"
          value={allowanceText(s.allowance, s.allowanceCapped)}
          note={`${depthLabel(HEADLINE_PROMPT_TOKENS)}-token prompt, 5-minute task`}
        />
      </section>
      <div class="table-wrap">
        <table class="data">
          <thead>
            <tr>
              <th>Benchmark</th>
              <th>Tier</th>
              <th class="num">Solved</th>
              <th class="num">Tasks</th>
              <th class="num">Allowance</th>
              <th class="num">Length stops</th>
              <th class="num">s / task</th>
              <th>Harness</th>
              <th>Run</th>
            </tr>
          </thead>
          <tbody>
            {results.map(({ run, e }) => {
              const v = s.scores[e.task];
              const metric = (key: string) => pick(run, key, { method: e.task })?.value;
              return (
                <tr>
                  <td>
                    {e.task}
                    <div class="muted small">{e.metric}</div>
                  </td>
                  <td>{run.tier}</td>
                  <td class="num">{v ? <>{num(v.value, 1)}<span class="muted small"> ± {num(v.stderr, 1)}</span></> : DASH}</td>
                  <td class="num">{e.n_tasks != null ? `${e.n_tasks}${e.attempts_per_task && e.attempts_per_task > 1 ? ` × ${e.attempts_per_task}` : ''}` : DASH}</td>
                  <td class="num">{num(metric('eval_allowance_tokens'), 0)}</td>
                  <td class="num">{num(metric('eval_length_stops'), 0)}</td>
                  <td class="num">{num(metric('eval_seconds_per_task'), 0)}</td>
                  <td>{e.harness ?? DASH}{e.harness_version ? <span class="muted small"> {e.harness_version}</span> : ''}</td>
                  <td><a href={`/runs/${run.id}`}>{date(run.started_at)}</a></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {(s.cfg.evalsQuick?.throttled || s.cfg.evalsDeep?.throttled) && (
        <p class="warn">⚠ An eval run hit throttling. Quick-tier allowances were fixed in advance, so those results still count; a throttled deep-tier run is shown but never ranked.</p>
      )}
    </>
  );
};

const EvalTable = (props: { evals: EvalRow[] }) => (
  <div class="table-wrap">
    <table class="data">
      <thead><tr><th>Task</th><th>Metric</th><th class="num">Value</th><th class="num">± se</th><th class="num">Tasks</th><th class="num">Attempts</th><th>Harness</th><th>Subset</th></tr></thead>
      <tbody>
        {props.evals.map((e) => (
          <tr>
            <td>{e.task}</td>
            <td>{e.metric}{e.filter && e.filter !== 'none' ? ` (${e.filter})` : ''}</td>
            <td class="num">{num(e.value * 100, 1)}%</td>
            <td class="num">{e.stderr != null ? `${num(e.stderr * 100, 1)}%` : DASH}</td>
            <td class="num">{e.n_tasks ?? e.n_samples ?? DASH}</td>
            <td class="num">{e.attempts_per_task ?? DASH}</td>
            <td>{e.harness ?? DASH}{e.harness_version ? ` ${e.harness_version}` : ''}</td>
            <td><code class="small">{e.subset_id ?? DASH}</code></td>
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);
