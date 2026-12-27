import type { Board } from './board.ts';
import { PAUSE_TEXT, type HostingView } from './status.ts';

/** All the chat page says about the model: its name once it is ready, or why it isn't. Nothing else on that page changes with it. */
export type Hosting = { ready: boolean; text: string };

/** What a model without a name is called. */
export const UNNAMED = 'Local model';

export function describeHosting(view: HostingView, boards: Board[]): Hosting {
  const baseName = (slug: string | null | undefined) => boards.flatMap((b) => b.standings).find((s) => s.m.slug === slug)?.m.base.name;
  const off = (text: string) => ({ ready: false, text });

  if (view.state === 'lab') return off(`Chat is off. ${view.note}`);
  if (view.state === 'offline') return off('Chat is off. The model is not running.');
  if (view.state === 'paused') return off(`Chat is paused. The GPU is ${PAUSE_TEXT[view.reason]} ${baseName(view.model.slug) ?? view.model.name}.`);
  const { hosted } = view, name = baseName(hosted?.model_slug) ?? hosted?.model_name ?? hosted?.ref?.split('/')[0] ?? UNNAMED;
  return view.state === 'starting' ? off(`${name} is loading. This takes a few minutes.`) : { ready: true, text: name };
}
