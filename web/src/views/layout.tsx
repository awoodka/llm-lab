import type { Child } from 'hono/jsx';
import { raw } from 'hono/html';
import { DASH } from '../format.ts';
import type { Hardware, Run } from '../queries.ts';
import { siteConfig } from '../site.ts';
import { asset } from '../static.ts';

/** Compact chart description; public/charts.js turns it into a Chart.js config using CSS color tokens. */
export type ChartSpec = {
  type: 'bar-h' | 'line';
  unit: string;
  xLabel?: string;
  /** Unit of a line chart's x value in its tooltip. Seconds when left out. */
  xUnit?: string;
  yLabel?: string;
  categories?: string[];
  links?: string[];
  series: {
    label: string;
    /** 1 is the accent color, 2 a paler one. */
    slot: number;
    data: (number | null)[] | { x: number; y: number }[];
    stddev?: (number | null)[];
  }[];
};

export type Tab = 'home' | 'benchmarks';

const DEFAULT_DESCRIPTION =
  'Open-weight language models on a single RTX 3090: how many tasks each one solves, and the time, energy and VRAM it takes.';

/** Page shell: header nav, which the homepage does without, Open Graph tags, and the chart scripts only on pages that draw charts. */
export const Layout = (props: {
  title: string;
  tab?: Tab;
  /** Path of this page, for og:url. */
  path: string;
  children: Child;
  description?: string;
  footer?: Child;
  charts?: boolean;
}) => {
  const { publicOrigin, chatUrl } = siteConfig();
  const title = props.title.includes('Local Inference') ? props.title : `${props.title} · Local Inference`;
  const description = props.description ?? DEFAULT_DESCRIPTION;
  return (
    <>
      {raw('<!doctype html>')}
      <html lang="en">
        <head>
          <meta charset="utf-8" />
          <meta name="viewport" content="width=device-width, initial-scale=1" />
          <title>{title}</title>
          <meta name="description" content={description} />
          <meta property="og:site_name" content="Local Inference" />
          <meta property="og:type" content="website" />
          <meta property="og:title" content={title} />
          <meta property="og:description" content={description} />
          {publicOrigin && <meta property="og:url" content={`${publicOrigin}${props.path}`} />}
          <link rel="icon" href="/static/favicon.svg" type="image/svg+xml" />
          <link rel="preload" href="/static/young-serif-latin.woff2" as="font" type="font/woff2" crossorigin="" />
          <link rel="preload" href="/static/host-grotesk-latin.woff2" as="font" type="font/woff2" crossorigin="" />
          <link rel="stylesheet" href={asset('/static/theme.css')} />
          <link rel="stylesheet" href={asset('/static/style.css')} />
        </head>
        <body>
          {props.tab !== 'home' && (
            <header class="site">
              <a href="/" class="brand">Local Inference</a>
              <nav aria-label="Sections">
                <a href="/benchmarks" aria-current={props.tab === 'benchmarks' ? 'page' : undefined}>Benchmarks</a>
                {chatUrl && <a href={chatUrl}>Chat</a>}
              </nav>
            </header>
          )}
          <main>{props.children}</main>
          {props.footer && <footer class="site">{props.footer}</footer>}
          {props.charts && (
            <>
              <script src={asset('/static/chart.umd.min.js')} defer></script>
              <script src={asset('/static/charts.js')} defer></script>
            </>
          )}
        </body>
      </html>
    </>
  );
};

export const Chart = (props: { id: string; title: string; subtitle?: string; spec: ChartSpec; height: number }) => (
  <figure class="chart">
    <figcaption>
      <h3>{props.title}</h3>
      {props.subtitle && <p class="muted">{props.subtitle}</p>}
    </figcaption>
    <div class="chart-box" style={`height:${props.height}px`}>
      <canvas data-chart={props.id} role="img" aria-label={props.title}></canvas>
    </div>
    <script
      type="application/json"
      id={props.id}
      dangerouslySetInnerHTML={{ __html: JSON.stringify(props.spec).replace(/</g, '\\u003c') }}
    />
  </figure>
);

/** One reading over a run. A chat benchmark takes minutes and a coding run hours, so the two count time differently. */
export const telemetryChart = (run: Run, field: string, label: string, unit: string): ChartSpec => {
  const hours = run.kind === 'evals';
  return {
    type: 'line', unit, xLabel: hours ? 'hours into the run' : 'seconds into run', xUnit: hours ? 'h' : undefined, yLabel: label,
    series: [{ label, slot: 1, data: run.telemetry.map((s) => ({ x: hours ? s.t / 3600 : s.t, y: field === 'vram_mb' ? s[field] / 1024 : s[field] })) }],
  };
};

export const Tile = (props: { label: string; value: string; unit?: string; note?: Child }) => (
  <div class="tile">
    <div class="tile-label">{props.label}</div>
    <div class="tile-value">
      {props.value}
      {props.unit && props.value !== DASH && <span class="tile-unit"> {props.unit}</span>}
    </div>
    {props.note && <div class="tile-note">{props.note}</div>}
  </div>
);

export const HardwareFooter = (props: Hardware) => (
  <>
    {props.hardware.map((h) => (
      <p>
        {h.gpu_name} ({Math.round(h.gpu_vram_mb / 1024)} GB, {h.power_limit_w} W limit, driver {h.driver}, CUDA {h.cuda}) · {h.cpu_model},{' '}
        {h.cpu_threads_visible} threads · {Math.round(h.ram_mb / 1024)} GB RAM
      </p>
    ))}
    {props.builds.length > 0 && (
      <p>Engine builds: {props.builds.map((b) => `${b.engine}@${b.commit_sha ?? '?'}`).join(', ')}</p>
    )}
  </>
);
