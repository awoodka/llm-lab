import type { Board, Standing, Task } from '../board.ts';
import { tasksText, verdict } from '../board.ts';
import { DASH, engineLabel, num } from '../format.ts';
import type { Attempt, RunSummary } from '../queries.ts';

const name = (s: Standing) => s.m.base.name;
const percent = (share: number) => `${num(share * 100, 0)}%`;
const sentence = (slug: string) => slug[0].toUpperCase() + slug.slice(1).replaceAll('-', ' ');

function outcome(a: Attempt): string {
  if (a.passed) return 'solved';
  if (a.timed_out) return 'ran out of time';
  return 'not solved';
}

/** The verdict, the models, then the tasks they differ on. `href` is a model's page. */
export const CodingBoard = (props: { board: Board; href: (s: Standing) => string }) => {
  const { board: b, href } = props;
  return (
    <>
      <p class="verdict">{verdict(b)}</p>
      <div class="table-wrap">
        <table class="data">
          <thead>
            <tr>
              <th class="num">Rank</th><th>Model</th><th class="num">Tasks solved</th><th>Likely range</th>
              <th class="num">Out of time</th><th class="num">Minutes per task</th><th class="num">Tokens/s</th>
            </tr>
          </thead>
          <tbody>
            {b.standings.map((s) => (
              <tr>
                <td class="num rank">{s.tied ? `=${s.rank}` : s.rank}</td>
                <td>
                  <div class="model-name"><a href={href(s)}>{name(s)}</a></div>
                  <div class="muted small model-sub">{s.m.quant} · {engineLabel(s.m.engine)} · {s.cfg.name}</div>
                </td>
                <td class="num"><strong>{tasksText(s.solved)}</strong> of {b.tasks.length}<div class="muted small">{percent(s.solved / b.tasks.length)}</div></td>
                <td><Range s={s} n={b.tasks.length} /></td>
                <td class="num">{s.timeouts} of {b.tasks.length * b.rounds}</td>
                <td class="num">{num(s.minutes, 1)}</td>
                <td class="num">{num(s.tps, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p class="muted small">
        Every model tries every task {b.rounds === 1 ? 'once' : b.rounds === 2 ? 'twice' : `${b.rounds} times`}, and tasks solved is the average round. Models
        share a rank when the gap between them could be luck. Minutes per task is the median. Tokens/s includes the time spent reading prompts.
      </p>

      {b.standings.length > 1 && b.split.length > 0 && (
        <>
          <h2>Where the models differ</h2>
          <p class="meta">One mark for each round. ✓ is solved, ✗ is not. Hover over a mark to see how the try ended.</p>
          <div class="table-wrap">
            <table class="data grid">
              <thead><tr><th>Task</th>{b.standings.map((s) => <th class="tries">{name(s)}</th>)}</tr></thead>
              <tbody>
                {byCategory(b.split).map(([category, tasks]) => (
                  <>
                    <tr class="group-row"><td colspan={b.standings.length + 1}>{sentence(category)}</td></tr>
                    {tasks.map((t) => (
                      <tr>
                        <td>{t.id} <span class="muted small">{t.difficulty}</span></td>
                        {b.standings.map((s) => <td class="tries"><Tries attempts={s.byTask.get(t.id)!} /></td>)}
                      </tr>
                    ))}
                  </>
                ))}
              </tbody>
            </table>
          </div>
          <TaskList title="solved by every model, every time" tasks={b.solvedByAll} />
          <TaskList title="never solved by any model" tasks={b.solvedByNone} />
        </>
      )}
    </>
  );
};

/** Tasks solved as a dot, with the likely range as a line behind it, on a scale from none to all of the tasks. */
const Range = ({ s, n }: { s: Standing; n: number }) => {
  const at = (tasks: number) => `${(tasks / n) * 100}%`;
  const text = `${tasksText(s.range.lo)} to ${tasksText(s.range.hi)}`;
  return (
    <div title={`Solved ${tasksText(s.solved)} of ${n}. Another set of tasks like these would likely give ${text}.`}>
      <div class="range" aria-hidden="true">
        <span class="range-line" style={`left:${at(s.range.lo)};width:${at(s.range.hi - s.range.lo)}`}></span>
        <span class="range-dot" style={`left:${at(s.solved)}`}></span>
      </div>
      <div class="muted small">{text}</div>
    </div>
  );
};

const Tries = ({ attempts }: { attempts: Attempt[] }) => (
  <>
    {attempts.map((a) => (
      <span class={a.passed ? 'try pass' : 'try fail'} role="img" aria-label={`Round ${a.round}: ${outcome(a)}`} title={`Round ${a.round}: ${outcome(a)}, ${num(a.work_s / 60, 1)} min`}>
        {a.passed ? '✓' : '✗'}
      </span>
    ))}
  </>
);

const TaskList = ({ title, tasks }: { title: string; tasks: Task[] }) =>
  tasks.length === 0 ? null : (
    <details class="task-list">
      <summary>{tasks.length} {tasks.length === 1 ? 'task' : 'tasks'} {title}</summary>
      <p class="muted">{tasks.map((t) => t.id).join(', ')}</p>
    </details>
  );

function byCategory(tasks: Task[]): [string, Task[]][] {
  const out = new Map<string, Task[]>();
  for (const t of tasks) out.set(t.category, [...(out.get(t.category) ?? []), t]);
  return [...out].sort(([a], [b]) => a.localeCompare(b));
}

/** Every try of one run, for its own page. */
export const AttemptsTable = ({ run }: { run: RunSummary }) => (
  <div class="table-wrap">
    <table class="data">
      <thead>
        <tr>
          <th>Task</th><th class="num">Round</th><th>Result</th><th class="num">Minutes</th><th class="num">Turns</th>
          <th class="num">Tokens read</th><th class="num">Cached</th><th class="num">Tokens written</th><th class="num">Thinking</th><th class="num">GPU Wh</th>
        </tr>
      </thead>
      <tbody>
        {[...run.attempts].sort((a, b) => a.task.localeCompare(b.task) || a.round - b.round).map((a) => (
          <tr>
            <td>{a.task}<div class="muted small">{sentence(a.category)}</div></td>
            <td class="num">{a.round}</td>
            <td>
              <span class={a.passed ? 'try pass' : 'try fail'} aria-hidden="true">{a.passed ? '✓' : '✗'}</span> {outcome(a)}
              {a.passed && a.timed_out && <span class="muted small"> · used all its time</span>}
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
