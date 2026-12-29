import { Hono, type Context } from 'hono';
import { boards } from '../board.ts';
import { describeHosting } from '../hosting.ts';
import type { Db } from '../db.ts';
import { bestConfig, getHardware, getHistory, getHosted, getModel, getModels, getPause, getRun, fastestChat } from '../queries.ts';
import { hostingView, type ProbeFn } from '../status.ts';
import { BenchmarksPage } from '../views/benchmarks.tsx';
import { HomePage } from '../views/home.tsx';
import { Layout } from '../views/layout.tsx';
import { Methodology } from '../views/methodology.tsx';
import { ModelPage } from '../views/model.tsx';
import { RunPage } from '../views/run.tsx';

/** Branded 404, registered on the top-level pages app (see app.ts). */
export function notFoundPage(c: Context) {
  return c.html(
    <Layout title="Not found" path={c.req.path}>
      <h1>Not found</h1>
      <p><a href="/">Homepage</a> · <a href="/benchmarks">All benchmarks</a></p>
    </Layout>,
    404,
  );
}

export function pageRoutes(db: Db, probe: ProbeFn) {
  const app = new Hono();
  const hosting = async () => hostingView(await probe(), getHosted(db), getPause(db));

  app.get('/', async (c) => c.html(<HomePage board={boards(getModels(db))[0]} view={await hosting()} hardware={getHardware(db)} />));

  // alexwoodka.com reads the lead speed at build time for its footer
  app.get('/status.json', (c) => {
    const lead = fastestChat(getModels(db));
    return lead ? c.json({ decode_tok_s: lead.metric.value }) : c.notFound();
  });

  // The chat page reads what is running, or why nothing is.
  app.get('/hosting.json', async (c) => c.json(describeHosting(await hosting(), boards(getModels(db)))));

  app.get('/benchmarks', (c) => c.html(<BenchmarksPage boards={boards(getModels(db))} />));

  app.get('/methodology', (c) =>
    c.html(
      <Layout
        title="How it's measured"
        tab="benchmarks"
        path="/methodology"
        description="How Local Inference measures models on one RTX 3090: coding tasks from Terminal-Bench 2.1, reasoning on chess puzzles, the chat benchmark, explicit engine flags, GPU telemetry, power and efficiency, and limits."
      >
        <Methodology {...getHardware(db)} />
      </Layout>,
    ),
  );

  app.get('/m/:slug', (c) => {
    const model = getModel(db, c.req.param('slug'));
    if (!model) return c.notFound();
    const models = getModels(db);
    const results = boards(models);
    const tested = results.flatMap((b) => b.standings).find((s) => s.m.id === model.id)?.cfg.slug;
    const cfg = model.configs.find((x) => x.slug === (c.req.query('c') ?? tested)) ?? bestConfig(model);
    if (!cfg) return c.notFound();
    return c.html(<ModelPage model={model} cfg={cfg} boards={results} models={models} history={getHistory(db, cfg.id)} hardware={getHardware(db)} />);
  });

  app.get('/runs/:id', (c) => {
    const run = getRun(db, c.req.param('id'));
    return run ? c.html(<RunPage run={run} />) : c.notFound();
  });

  return app;
}
