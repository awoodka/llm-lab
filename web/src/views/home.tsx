import { peakVram, tasksText, verdict, type Board } from '../board.ts';
import { DASH, engineLabel, modelUrl, num } from '../format.ts';
import { frontier, modelMap, type Dot } from '../map.ts';
import type { Hardware } from '../queries.ts';
import { siteConfig } from '../site.ts';
import type { HostingView } from '../status.ts';
import { Layout } from './layout.tsx';
import { StatusLine } from './status.tsx';

const CODE = 'https://github.com/awoodka/llm-lab';

/** Where to go, what it runs on, and one picture: the tasks each model solves against its speed. */
export const HomePage = ({ board, view, hardware }: { board: Board | undefined; view: HostingView; hardware: Hardware }) => {
  const { chatUrl } = siteConfig();
  return (
    <Layout title="Local Inference · open-weight LLMs on one RTX 3090" tab="home" path="/">
      <div class="home">
        <section>
          <h1>Local Inference</h1>
          <p class="lead">Open-weight models on one RTX 3090. Each gets its own tuned setup{board && ` and the same ${board.benchmark.kind.toLowerCase()} ${board.benchmark.item}s`}.</p>
          <nav aria-label="Sections">
            <div>{chatUrl ? <a href={chatUrl}>Chat</a> : 'Chat'}<StatusLine view={view} /></div>
            <a href="/benchmarks">Benchmarks</a>
            <a href={CODE}>Code</a>
          </nav>
          <Machine {...hardware} />
        </section>
        {board ? <SpeedMap b={board} /> : <section class="empty">No published results yet.</section>}
      </div>
    </Layout>
  );
};

const Machine = ({ hardware: [h], builds }: Hardware) => h && (
  <dl>
    <dt>GPU</dt><dd>{h.gpu_name.replace(/^NVIDIA (GeForce )?/, '')}, {Math.round(h.gpu_vram_mb / 1024)} GB, {h.power_limit_w} W</dd>
    <dt>CPU</dt><dd>{h.cpu_model.replace(/^AMD |^Intel\S* |\s+\d+-Core Processor$/g, '')}</dd>
    <dt>RAM</dt><dd>{Math.round(h.ram_mb / 1024)} GB</dd>
    <dt>Engines</dt><dd>{[...new Set(builds.map((b) => engineLabel(b.engine)))].join(', ')}</dd>
  </dl>
);

const percent = (share: number) => `${(share * 100).toFixed(2)}%`;

const SpeedMap = ({ b }: { b: Board }) => {
  const { dots, solved, speed } = modelMap(b);
  const best = frontier(dots);
  return (
    <figure class="map">
      <figcaption>{b.benchmark.kind} {b.benchmark.item}s solved, of {b.tasks}</figcaption>
      <div class="plot">
        {solved.map((t) => <span class="line" style={`bottom:${percent(t.at)}`}>{t.value}</span>)}
        {speed.map((t) => <span class="tick" style={`left:${percent(t.at)}`}>{t.value}</span>)}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <polyline points={best.map((d) => `${d.x * 100},${100 - d.y * 100}`).join(' ')} />
        </svg>
        {dots.map((d) => <Spot b={b} d={d} />)}
      </div>
      <p class="axis">Tokens per second →</p>
      <p>{best.length > 1 && 'The dashed line joins the best trade-offs. '}{verdict(b)}</p>
    </figure>
  );
};

/** A model's dot and name. Pointing at it swaps the setup for the two numbers it stands on. */
const Spot = ({ b, d: { s, x, y, best, side } }: { b: Board; d: Dot }) => {
  const vram = peakVram([s]);
  return (
    <a class={`spot ${best ? 'best ' : ''}${side}`} style={`left:${percent(x)};bottom:${percent(y)}`} href={modelUrl(s.m.slug, s.cfg.slug)}>
      <span>
        {s.name}
        <small>{s.m.quant} · {vram ? `${num(vram / 1024, 1)} GB` : DASH}</small>
        <small>{tasksText(s.solved)} {b.benchmark.item}s · {num(s.tps, 0)} tok/s</small>
      </span>
    </a>
  );
};
