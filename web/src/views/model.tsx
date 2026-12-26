import { tasksText, type Board } from '../board.ts';
import { DASH, date, engineLabel, gb, methodLabel, modelUrl, num, runKind } from '../format.ts';
import {
  CHAT_COHORTS, chatHeadline, chatRows, pick,
  type ChatRow, type ConfigView, type Hardware, type MetricRow, type ModelView, type Run,
} from '../queries.ts';
import { Chart, HardwareFooter, Layout, Tile, telemetryChart, type ChartSpec } from './layout.tsx';

const sd = (m?: MetricRow) => (m?.stddev != null ? `± ${num(m.stddev)}` : undefined);

/** One config of a model. `models` are all of them, to compare it with, and `history` is every run of the config. */
export const ModelPage = (props: {
  model: ModelView; cfg: ConfigView; coding: Board | null; models: ModelView[]; history: Run[]; hardware: Hardware;
}) => {
  const { model, cfg, coding, models, history, hardware } = props;
  const ch = chatHeadline(cfg);
  return (
    <Layout
      title={model.name}
      tab="benchmarks"
      path={modelUrl(model.slug, cfg.slug)}
      description={`${model.name} (${cfg.name}, ${engineLabel(model.engine)}) on a single RTX 3090. ${ch.decode ? `${num(ch.decode.value)} t/s chat generation. ` : ''}Launch command, settings and benchmark results.`}
      charts
      footer={<HardwareFooter {...hardware} />}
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
        <h2>Coding</h2>
        <Coding cfg={cfg} coding={coding} />
      </section>

      <Settings model={model} cfg={cfg} />

      {cfg.chat && <ChatBenchmark model={model} chat={cfg.chat} ch={ch} models={models} />}

      <section>
        <h2>Quality</h2>
        <p class="muted">Not measured yet: perplexity and KL-divergence against a reference quant.</p>
      </section>

      {cfg.liveBench.length > 0 && (
        <section>
          <h2>LiveBench</h2>
          <p class="muted small">An older test that is no longer ranked. <a href="/methodology#livebench">What it measured</a></p>
          <LiveBench runs={cfg.liveBench} />
        </section>
      )}

      <section>
        <h2>Run history</h2>
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>Date</th><th>Kind</th><th>Engine build</th><th>Driver</th><th class="num">Duration</th><th>Flags</th></tr></thead>
            <tbody>
              {history.map((r) => (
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
    </Layout>
  );
};

/** Where one config stands on the coding tasks. */
const Coding = (props: { cfg: ConfigView; coding: Board | null }) => {
  const { cfg, coding } = props;
  const s = coding?.standings.find((x) => x.cfg.id === cfg.id);
  if (!coding || !s) return <p class="muted">Not measured yet.</p>;
  return (
    <>
      <section class="tiles">
        <Tile label="Tasks solved" value={tasksText(s.solved)} unit={`of ${coding.tasks.length}`} note={`likely range ${tasksText(s.range.lo)} to ${tasksText(s.range.hi)}`} />
        <Tile label="Rank" value={s.tied ? `=${s.rank}` : String(s.rank)} unit={`of ${coding.standings.length}`} note={s.tied ? 'too close to call' : undefined} />
        <Tile label="Out of time" value={String(s.timeouts)} unit={`of ${coding.tasks.length * coding.rounds} tries`} />
        <Tile label="Median time per task" value={num(s.minutes, 1)} unit="min" />
        <Tile label="Generation while working" value={num(s.tps, 0)} unit="t/s" note="includes reading prompts" />
      </section>
      <p class="muted small"><a href={`/runs/${s.run.id}`}>Every task of this run</a> · <a href="/benchmarks?view=coding">Compare models</a> · <a href="/methodology#coding">How it's measured</a></p>
    </>
  );
};

/** The launch command, and the settings with those that differ between the model's configs marked. */
const Settings = ({ model, cfg }: { model: ModelView; cfg: ConfigView }) => {
  const paramKeys = [...new Set(model.configs.flatMap((x) => Object.keys(x.params)))];
  const differs = (k: string) => new Set(model.configs.map((x) => JSON.stringify(x.params[k] ?? null))).size > 1;
  const showVal = (v: unknown) => (v == null ? DASH : typeof v === 'object' ? JSON.stringify(v) : String(v));
  return (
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
  );
};

const ChatBenchmark = ({ model, chat, ch, models }: { model: ModelView; chat: Run; ch: ChatRow['ch']; models: ModelView[] }) => {
  // Every config of the same base model with a chat benchmark, on any engine: the like-for-like comparison.
  const sameBase = chatRows(models.filter((m) => m.base.slug === model.base.slug))
    .filter((r) => r.ch.decode)
    .sort((a, b) => b.ch.decode!.value - a.ch.decode!.value);
  const engineChart: ChartSpec = {
    type: 'bar-h', unit: 't/s', xLabel: 'decode tokens / second',
    categories: sameBase.map((r) => `${r.m.name} · ${r.cfg.name} · ${engineLabel(r.m.engine)}`),
    links: sameBase.map((r) => modelUrl(r.m.slug, r.cfg.slug)),
    series: CHAT_COHORTS.map((method, i) => {
      const pts = sameBase.map((r) => pick(r.cfg.chat, 'decode_tps', method));
      return { label: methodLabel(method), slot: i + 1, data: pts.map((p) => p?.value ?? null), stddev: pts.map((p) => p?.stddev ?? null) };
    }),
  };
  const anyAccept = CHAT_COHORTS.some((method) => pick(chat, 'spec_accept_len', method));
  return (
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
            {CHAT_COHORTS.filter((method) => pick(chat, 'decode_tps', method)).map((method) => {
              const m = (key: string) => pick(chat, key, method);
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
        {ch.ram ? `${num(ch.ram.value / 1024, 1)} GB` : DASH} · <a href={`/runs/${chat.id}`}>Run of {date(chat.started_at)}</a>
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
      {chat.telemetry.length > 1 && (
        <div class="grid-2">
          <Chart id="chart-chat-power" title="GPU power during the run" spec={telemetryChart(chat, 'power_w', 'GPU power', 'W')} height={200} />
          <Chart id="chart-chat-vram" title="VRAM during the run" spec={telemetryChart(chat, 'vram_mb', 'VRAM', 'GB')} height={200} />
        </div>
      )}
    </section>
  );
};

/** One config's LiveBench results, and how they were measured. */
const LiveBench = ({ runs }: { runs: Run[] }) => {
  const cap = runs.map((run) => run.raw.cap?.cap_tokens).find((tokens) => tokens != null);
  return (
    <>
      <section class="tiles">
        <Tile
          label="Answer cap"
          value={cap == null ? DASH : `${num(cap, 0)} tokens`}
          note="per answer, thinking included"
        />
      </section>
      <div class="table-wrap">
        <table class="data">
          <thead>
            <tr>
              <th>Benchmark</th>
              <th class="num">Solved</th>
              <th class="num">Tasks</th>
              <th class="num">Length stops</th>
              <th class="num">s / task</th>
              <th>Harness</th>
              <th>Run</th>
            </tr>
          </thead>
          <tbody>
            {runs.flatMap((run) => run.evals.map((e) => {
              const metric = (key: string) => pick(run, key, e.task)?.value;
              return (
                <tr>
                  <td>
                    {e.task}
                    <div class="muted small">{e.metric}</div>
                  </td>
                  <td class="num">{num(e.value * 100, 1)}{e.stderr != null && <span class="muted small"> ± {num(e.stderr * 100, 1)}</span>}</td>
                  <td class="num">{e.n_tasks != null ? `${e.n_tasks}${e.attempts_per_task && e.attempts_per_task > 1 ? ` × ${e.attempts_per_task}` : ''}` : DASH}</td>
                  <td class="num">{num(metric('eval_length_stops'), 0)}</td>
                  <td class="num">{num(metric('eval_seconds_per_task'), 0)}</td>
                  <td>{e.harness ?? DASH}{e.harness_version ? <span class="muted small"> {e.harness_version}</span> : ''}</td>
                  <td><a href={`/runs/${run.id}`}>{date(run.started_at)}</a></td>
                </tr>
              );
            }))}
          </tbody>
        </table>
      </div>
      {runs.some((run) => run.throttled) && (
        <p class="warn">⚠ An eval run hit throttling. Its scores still count, since the answer cap doesn't depend on speed; its timings may be slow.</p>
      )}
    </>
  );
};
