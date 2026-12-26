import { board, tasksText, verdict } from '../board.ts';
import { engineLabel, modelUrl, num } from '../format.ts';
import { siteSummary, type ConfigView, type Hardware, type ModelView } from '../queries.ts';
import { siteConfig } from '../site.ts';
import type { HostingView } from '../status.ts';
import { HardwareFooter, Layout, Tile } from './layout.tsx';
import { StatusLine } from './status.tsx';

const INTRO =
  "Local Inference is my lab for running open-weight language models on one RTX 3090 at its stock 350 W. I tune a setup for each model, give them all the same real coding and terminal tasks, and count how many they solve. Every number comes from a scripted, hash-locked config, so results are reproducible.";

/** The intro, the headline numbers, and the ways into chat and benchmarks. */
export const HomePage = ({ models, view, hardware }: { models: ModelView[]; view: HostingView; hardware: Hardware }) => {
  const { chatUrl } = siteConfig();
  // The coding ranking leads once there is one; until then the speed tiles stand.
  const coding = board(models);
  const summary = siteSummary(models);
  const lead = summary.fastestChat;
  const withEngine = (x: { m: ModelView; cfg: ConfigView }) => <><a href={modelUrl(x.m.slug, x.cfg.slug)}>{x.m.name}</a> · {engineLabel(x.m.engine)}</>;
  return (
    <Layout title="Local Inference · open-weight LLMs on one RTX 3090" tab="home" path="/" footer={<HardwareFooter {...hardware} />}>
      <section class="intro">
        <h1>Local Inference</h1>
        <p class="lead">{INTRO}</p>
        <p><a href="/methodology">How it's measured →</a></p>
      </section>

      {coding ? (
        <section aria-label="Headline results">
          <p class="verdict">{verdict(coding)} <a href="/benchmarks">See every task →</a></p>
          <div class="tiles">
            {coding.standings.slice(0, 3).map((s) => (
              <Tile
                label={s.m.base.name}
                value={tasksText(s.solved)}
                unit={`of ${coding.tasks.length} tasks`}
                note={<a href={modelUrl(s.m.slug, s.cfg.slug)}>median {num(s.minutes, 1)} min per task</a>}
              />
            ))}
          </div>
        </section>
      ) : lead ? (
        <section class="tiles" aria-label="Headline results">
          <Tile label="Fastest chat generation" value={num(lead.metric.value)} unit="t/s" note={withEngine(lead)} />
          {summary.efficient && (
            <Tile label="Best chat efficiency" value={num(summary.efficient.metric.value)} unit="tok/J" note={withEngine(summary.efficient)} />
          )}
          <Tile label="Benchmarked" value={String(summary.models)} unit={summary.models === 1 ? 'model' : 'models'} note={`${summary.configs} ${summary.configs === 1 ? 'config' : 'configs'}`} />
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
          <p>Models ranked by the coding tasks they solve, and their speed measured separately: chat generation, VRAM, power and efficiency, with the exact launch command for each.</p>
          <a class="button primary" href="/benchmarks">View benchmarks →</a>
        </article>
      </section>
    </Layout>
  );
};
