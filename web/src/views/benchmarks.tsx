import type { Published } from '../benchmarks.ts';
import { peakVram, place, tasksText, type Board, type Split, type Standing } from '../board.ts';
import { DASH, engineLabel, modelUrl, num } from '../format.ts';
import type { ModelView } from '../queries.ts';
import { Layout } from './layout.tsx';

/** Every model on every benchmark at a glance, then each benchmark in depth, then what the models run with. */
export const BenchmarksPage = ({ boards }: { boards: Board[] }) => (
  <Layout
    title="Benchmarks"
    tab="benchmarks"
    path="/benchmarks"
    description="Open-weight models on one RTX 3090: how many tasks each one solves, and the speed, time, tokens and energy it takes."
  >
    <h1>Benchmarks</h1>
    <p class="about">Open-weight models on one RTX 3090. <a href="/methodology">How it's measured</a></p>
    {boards.length > 1 && <Glance boards={boards} />}
    {boards.map((b) => <Depth b={b} />)}
    {boards.length > 0 ? <Setup boards={boards} /> : <section class="empty">No published results yet.</section>}
  </Layout>
);

const unit = (b: Board) => `${b.benchmark.item}s solved, of ${b.tasks}`;
const width = (value: number, of: number) => `width:${(value / of) * 100}%`;
const thousands = (n: number) => (n < 1000 ? num(n, 0) : `${num(n / 1000, n < 10_000 ? 1 : 0)}k`);
const NameLink = ({ s }: { s: Standing }) => <a href={modelUrl(s.m.slug, s.cfg.slug)}>{s.name}</a>;

const Glance = ({ boards }: { boards: Board[] }) => {
  const models = [...new Set(boards.flatMap((b) => b.standings.map((s) => s.m)))];
  const name = (m: ModelView) => (models.some((x) => x !== m && x.base.slug === m.base.slug) ? m.slug : m.base.name);
  // Sorting keeps the order of the first benchmark among models with as much green.
  const rows = models
    .map((m) => ({ m, results: boards.map((b) => b.standings.find((s) => s.m === m)) }))
    .sort((a, b) => b.results.filter((s) => s?.close).length - a.results.filter((s) => s?.close).length);
  return (
    <table class={boards.length > 3 ? 'glance many' : 'glance'} style={`--n:${boards.length}`}>
      <thead>
        <tr>
          <td><b>Green</b> is first, or too close to call. Most green on top.</td>
          {boards.map((b) => <th scope="col"><a href={`#${b.tier}`}><span>{b.benchmark.kind}</span><small>{unit(b)}</small></a></th>)}
        </tr>
      </thead>
      <tbody>
        {rows.map(({ m, results }) => (
          <tr>
            <th scope="row"><a href={modelUrl(m.slug)}>{name(m)}</a></th>
            {results.map((s, i) => {
              if (!s) return <td class="none"><span>Not tested</span></td>;
              const best = boards[i].standings[0].solved;
              return <td class={s.close ? 'close' : ''}><i style={`--v:${s.solved / best}`}></i><span class={s.solved === best ? 'first' : ''}>{tasksText(s.solved)}</span></td>;
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
};

const Head = ({ name, unit = '' }: { name: string; unit?: string }) => <th scope="col">{name}<small>{unit}</small></th>;

/** A number and its bar, the widest column of both tables. */
const Bar = ({ value, share }: { value: string; share: string }) => <td class="bar"><b>{value}</b><div><i style={share}></i></div></td>;

const Depth = ({ b }: { b: Board }) => {
  const { kind, name, item, limit, published } = b.benchmark;
  const close = b.standings.filter((s) => s.close), behind = b.standings.filter((s) => !s.close);
  // Minutes to one decimal say nothing about tries that take seconds.
  const inMinutes = b.standings.some((s) => s.minutes.total >= 3);
  const time = (minutes: number) => (inMinutes ? num(minutes, 1) : num(minutes * 60, 0));
  const timeUnit = inMinutes ? 'min' : 'sec';
  const row = (s: Standing) => (
    <tr>
      <th scope="row"><NameLink s={s} /></th>
      <Bar value={tasksText(s.solved)} share={width(s.solved, b.tasks)} />
      <td>{num(s.tps, 0)}</td><td>{time(s.minutes.total)}</td><td>{thousands(s.tokens.total)}</td><td>{num(s.wh, 1)}</td>
    </tr>
  );
  const group = (s: Standing) => { const [where, why] = place(b, s); return <>{where}<small>{why}</small></>; };
  return (
    <section class="bench" id={b.tier}>
      <h2>{kind}</h2>
      <p class="about">{name}. {b.tasks} {item}s, {b.rounds === 1 ? 'one try' : `${b.rounds} tries`} each, {limit}.</p>
      <table class="ranking">
        <colgroup><col class="name" /><col /><col span={4} class="number" /></colgroup>
        <thead>
          <tr class="over"><td colspan={3}></td><th colspan={3} scope="colgroup"><span>Per {item}</span></th></tr>
          <tr><th class="group close">{group(close[0])}</th><th scope="col" class="bar">Score<small>{unit(b)}</small></th><Head name="Speed" unit="tok/s" /><Head name="Time" unit={timeUnit} /><Head name="Tokens" /><Head name="Energy" unit="Wh" /></tr>
        </thead>
        <tbody class="close">{close.map(row)}</tbody>
        {behind.length > 0 && <tbody><tr><th class="group" colspan={6}>{group(behind[0])}</th></tr>{behind.map(row)}</tbody>}
      </table>
      <div class="splits">
        <Splits b={b} title="Time" unit={`${timeUnit} per ${item}`} keys={['model running', 'model waiting']} of={(s) => s.minutes} show={time} />
        <Splits b={b} title="Tokens" unit={`per ${item}`} keys={['thinking', 'reply']} of={(s) => s.tokens} show={thousands} />
      </div>
      {published && <Elsewhere p={published} item={item} />}
    </section>
  );
};

/** What others measured, for a sense of scale. */
const Elsewhere = ({ p, item }: { p: Published; item: string }) => (
  <details class="elsewhere">
    <summary>Scores published by {p.by}</summary>
    <p class="about">{p.differs}. Not measured here, so only a rough comparison. <a href={p.url}>Source</a>, read on {p.on}.</p>
    <table class="data">
      <thead><tr><th scope="col">Model</th><th scope="col" class="num">{item[0].toUpperCase()}{item.slice(1)}s solved</th></tr></thead>
      <tbody>{p.scores.map(([model, percent]) => <tr><td>{model}</td><td class="num">{percent}%</td></tr>)}</tbody>
    </table>
  </details>
);

/** One row a model: a bar in two parts, then both numbers. */
const Splits = (props: { b: Board; title: string; unit: string; keys: [string, string]; of: (s: Standing) => Split; show: (n: number) => string }) => {
  const { b, title, unit, keys, of, show } = props;
  const most = Math.max(...b.standings.map((s) => of(s).total));
  return (
    <figure>
      <figcaption>{title}<small>{unit}</small><span>{keys.map((key) => <><i></i>{key}</>)}</span></figcaption>
      {b.standings.map((s) => {
        const { total, parts } = of(s);
        return (
          <div class={s.close ? 'close' : ''}>
            <span>{s.name}</span>
            <div>{(parts ?? [total]).map((n) => <i style={width(n, most)}></i>)}</div>
            {(parts?.map(show) ?? [DASH, DASH]).map((text) => <b>{text}</b>)}
          </div>
        );
      })}
    </figure>
  );
};

const Setup = ({ boards }: { boards: Board[] }) => {
  const configs = [...Map.groupBy(boards.flatMap((b) => b.standings), (s) => s.cfg).values()];
  const vram = (of: Standing[]) => {
    const peak = peakVram(of);
    return peak ? <Bar value={num(peak / 1024, 1)} share={width(peak, of[0].run.gpu_vram_mb)} /> : <Bar value={DASH} share="" />;
  };
  const row = (of: Standing[]) => {
    const [s] = of, { params_b, active_params_b } = s.m.base;
    return (
      <tr>
        <th scope="row"><NameLink s={s} /></th>
        {vram(of)}
        <td>{s.m.quant}</td><td>{params_b ? `${params_b}B` : DASH}{active_params_b && ` (${active_params_b}B)`}</td><td>{s.cfg.name}</td>
      </tr>
    );
  };
  const engines = [...Map.groupBy(configs, ([s]) => s.m.engine)];
  const label = (engine: string) => (engine === 'vllm' ? 'vLLM, reserves VRAM up front' : engineLabel(engine));
  return (
    <section class="bench" id="setup">
      <h2>Setup</h2>
      <table class="ranking">
        <colgroup><col class="name" /><col /><col class="number" /><col class="params" /><col class="settings" /></colgroup>
        <thead>
          <tr><th class="group">{label(engines[0][0])}</th><th scope="col" class="bar">VRAM<small>GB, of {Math.round(configs[0][0].run.gpu_vram_mb / 1024)}</small></th><Head name="Quant" /><Head name="Parameters" unit="(active)" /><Head name="Settings" /></tr>
        </thead>
        {engines.map(([engine, of], i) => <tbody>{i > 0 && <tr><th class="group" colspan={5}>{label(engine)}</th></tr>}{of.map(row)}</tbody>)}
      </table>
      <h3>Launch commands</h3>
      {configs.map(([{ name, cfg, run }]) => (
        <details>
          <summary>{name}</summary>
          <code>{cfg.launch_command}</code>
          {run.launcher_repo && run.launcher_commit && (
            <a href={`https://github.com/${run.launcher_repo}/tree/${run.launcher_commit}`}>{run.launcher_repo} at {run.launcher_commit.slice(0, 7)}</a>
          )}
        </details>
      ))}
    </section>
  );
};
