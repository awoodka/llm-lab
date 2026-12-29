import { BENCHMARKS } from '../benchmarks.ts';
import { DASH, date, depthLabel, methodLabel, modelUrl, num, runKind } from '../format.ts';
import type { Attempt, EvalRow, MetricRow, Run } from '../queries.ts';
import { Chart, Layout, telemetryChart } from './layout.tsx';

/** Everything that was published about one run. */
export const RunPage = ({ run }: { run: Run }) => (
  <Layout title={`Run ${run.id.slice(0, 8)}`} tab="benchmarks" path={`/runs/${run.id}`} description={`Raw published record of one ${runKind(run)} run: ${run.model_name}, ${run.config_name}.`} charts={run.attempts.length > 0}>
    <p class="crumb"><a href={modelUrl(run.model_slug, run.config_slug)}>← {run.model_name} · {run.config_name}</a></p>
    <h1>Run {run.id.slice(0, 8)}</h1>
    <div class="table-wrap">
      <table class="data params">
        <tbody>
          <tr><td>Kind</td><td>{runKind(run)}</td></tr>
          <tr><td>Started</td><td>{date(run.started_at)} UTC</td></tr>
          <tr><td>Duration</td><td>{run.duration_s == null ? DASH : run.attempts.length ? `${num(run.duration_s / 3600, 1)} h` : `${num(run.duration_s, 0)} s`}</td></tr>
          <tr><td>Engine</td><td><code>{run.engine}@{run.commit_sha}</code> (build {run.engine_version ?? '?'})</td></tr>
          <tr><td>Driver</td><td>{run.driver}</td></tr>
          <tr><td>Throttled</td><td>{run.throttled ? `yes${run.raw.throttled_share != null ? `, in ${num(run.raw.throttled_share * 100, 1)}% of samples` : ''}` : 'no'}</td></tr>
          <tr><td>Command</td><td><code>{run.cli_args}</code></td></tr>
          <tr><td>Lab version</td><td><code>{run.lab_version}</code></td></tr>
        </tbody>
      </table>
    </div>
    {run.attempts.length > 0 && (
      <>
        <h2>Every task</h2>
        <AttemptsTable run={run} />
        <div class="grid-2">
          <Chart id="chart-run-power" title="GPU power during the run" subtitle="Average of every five minutes" spec={telemetryChart(run, 'power_w', 'GPU power', 'W')} height={200} />
          <Chart id="chart-run-temp" title="GPU temperature during the run" subtitle="Average of every five minutes" spec={telemetryChart(run, 'temp_c', 'GPU temperature', '°C')} height={200} />
        </div>
      </>
    )}
    {run.metrics.length > 0 && (
      <>
        <h2>Metrics</h2>
        <MetricTable metrics={run.metrics} />
      </>
    )}
    {run.evals.length > 0 && (
      <>
        <h2>Eval results</h2>
        <EvalTable evals={run.evals} />
      </>
    )}
    <h2>Raw</h2>
    <pre class="raw">{JSON.stringify(run.raw, null, 2)}</pre>
  </Layout>
);

const percent = (share: number) => `${num(share * 100, 0)}%`;
const sentence = (slug: string) => slug[0].toUpperCase() + slug.slice(1).replaceAll('-', ' ');

function outcome(a: Attempt, limit: string): string {
  if (a.passed) return 'solved';
  if (a.timed_out) return `ran out of ${limit}`;
  return 'not solved';
}

const AttemptsTable = ({ run }: { run: Run }) => {
  const { item, runsOut: { of: limit } } = BENCHMARKS.get(run.tier!)!;
  return (
    <div class="table-wrap">
      <table class="data">
        <thead>
          <tr>
            <th>{sentence(item)}</th><th class="num">Round</th><th>Result</th><th class="num">Minutes</th><th class="num">Turns</th>
            <th class="num">Tokens read</th><th class="num">Cached</th><th class="num">Tokens written</th><th class="num">Thinking</th><th class="num">GPU Wh</th>
          </tr>
        </thead>
        <tbody>
          {[...run.attempts].sort((a, b) => a.task.localeCompare(b.task) || a.round - b.round).map((a) => (
            <tr>
              <td>{a.task}<div class="muted small">{sentence(a.category)}</div></td>
              <td class="num">{a.round}</td>
              <td>
                <span class={a.passed ? 'try pass' : 'try fail'} aria-hidden="true">{a.passed ? '✓' : '✗'}</span> {outcome(a, limit)}
                {a.passed && a.timed_out && <span class="muted small"> · used all its {limit}</span>}
                {a.error && <span class="muted small"> · {a.error}</span>}
              </td>
              <td class="num">{num(a.work_s / 60, 1)}</td>
              <td class="num">{a.turns ?? DASH}</td>
              <td class="num">{num(a.prompt_tokens, 0)}</td>
              <td class="num">{a.cached_tokens != null && a.prompt_tokens ? percent(a.cached_tokens / a.prompt_tokens) : DASH}</td>
              <td class="num">{num(a.completion_tokens, 0)}</td>
              <td class="num">{a.reasoning_tokens != null && a.completion_tokens ? percent(a.reasoning_tokens / a.completion_tokens) : DASH}</td>
              <td class="num">{a.gpu_j != null ? num(a.gpu_j / 3600, 1) : DASH}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

const MetricTable = (props: { metrics: MetricRow[] }) => (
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

const EvalTable = (props: { evals: EvalRow[] }) => (
  <div class="table-wrap">
    <table class="data">
      <thead><tr><th>Task</th><th>Metric</th><th class="num">Value</th><th class="num">± se</th><th class="num">Tasks</th><th class="num">Attempts</th><th>Harness</th><th>Subset</th></tr></thead>
      <tbody>
        {props.evals.map((e) => (
          <tr>
            <td>{e.task}</td>
            <td>{e.metric}</td>
            <td class="num">{num(e.value * 100, 1)}%</td>
            <td class="num">{e.stderr != null ? `${num(e.stderr * 100, 1)}%` : DASH}</td>
            <td class="num">{e.n_tasks ?? DASH}</td>
            <td class="num">{e.attempts_per_task ?? DASH}</td>
            <td>{e.harness ?? DASH}{e.harness_version ? ` ${e.harness_version}` : ''}</td>
            <td><code class="small">{e.subset_id ?? DASH}</code></td>
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);
