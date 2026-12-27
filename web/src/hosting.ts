import { tasksText, type Board } from './board.ts';
import { PAUSE_TEXT, type HostingView } from './status.ts';

/** All the chat page says about the model. Nothing else on that page changes with the model. */
export type Hosting = { ready: boolean; title: string; line: string; solved: string | null };

export function describeHosting(view: HostingView, boards: Board[]): Hosting {
  const results = boards.flatMap((b) => b.standings.map((s) => ({ b, s })));
  const resultOf = (slug: string | null | undefined) => results.find(({ s }) => s.m.slug === slug);
  const down = (title: string, line: string) => ({ ready: false, title, line, solved: null });

  if (view.state === 'lab') return down('Chat is off', view.note);
  if (view.state === 'offline') return down('Chat is off', 'The model is not running.');
  if (view.state === 'paused') {
    const { slug, name } = view.model;
    return down('Chat is paused', `The GPU is ${PAUSE_TEXT[view.reason]} ${resultOf(slug)?.s.m.base.name ?? name}.`);
  }
  const { hosted } = view, result = resultOf(hosted?.model_slug);
  const title = result?.s.m.base.name ?? hosted?.model_name ?? hosted?.ref?.split('/')[0] ?? 'Local Inference';
  if (view.state === 'starting') return down(title, 'Loading. This takes a few minutes.');
  return {
    ready: true, title, line: 'Running on one RTX 3090.',
    solved: result ? `${tasksText(result.s.solved)} of ${result.b.tasks} ${result.b.benchmark.kind.toLowerCase()} ${result.b.benchmark.item}s` : null,
  };
}
