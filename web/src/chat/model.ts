import type { Answer, Message } from './store.ts';

/** Hears of an answer: the whole of it so far, each new piece, and the finished answer. */
export type Watcher = (event: 'answer' | 'thinking' | 'text' | 'end', data: unknown) => void;

const LONGEST_MS = 15 * 60_000;

/** The data of each server-sent event. */
async function* events(body: NonNullable<Response['body']>) {
  let rest = '';
  for await (const chunk of body.pipeThrough(new TextDecoderStream())) {
    const lines = (rest + chunk).split('\n');
    rest = lines.pop()!;
    for (const line of lines) if (line.startsWith('data:')) yield line.slice(5).trim();
  }
}

/** Asks an OpenAI-compatible server and fills in the answer as it comes. It stays `lost` unless something else ends it. */
export async function ask(url: string, messages: Message[], answer: Answer, stop: AbortSignal, tell: Watcher) {
  const signal = AbortSignal.any([stop, AbortSignal.timeout(LONGEST_MS)]);
  let first = 0, last = 0;
  const take = (part: 'thinking' | 'text', piece: string) => {
    last = performance.now();
    first ||= last;
    answer[part] += piece;
    const thought = part === 'text' && answer.thinking && answer.seconds === null;
    if (thought) answer.seconds = Math.round((last - first) / 100) / 10;
    if (thought) tell('answer', answer);
    else tell(part, piece);
  };
  try {
    const models = await (await fetch(`${url}/models`, { signal })).json();
    const res = await fetch(`${url}/chat/completions`, {
      method: 'POST',
      signal,
      headers: { 'content-type': 'application/json' },
      // No sampling settings: the model's launch settings decide. No max_tokens: vLLM refuses a long chat that has one.
      body: JSON.stringify({
        model: models.data[0].id,
        messages: messages.filter((m) => m.text).map((m) => ({ role: m.role, content: m.text })),
        stream: true,
        stream_options: { include_usage: true },
      }),
    });
    if (!res.ok) {
      if (res.status === 400 && /context/i.test(await res.text())) answer.end = 'full';
      else console.error(`the model server answered ${res.status}`);
      return;
    }
    for await (const data of events(res.body!)) {
      if (data === '[DONE]') {
        if (answer.end === 'lost') answer.end = 'done';
        break;
      }
      const { choices, usage, error } = JSON.parse(data);
      if (error) throw new Error('the model server sent an error');
      const { delta, finish_reason } = choices?.[0] ?? {};
      // llama.cpp's name for it, then vLLM's.
      const thinking = delta?.reasoning_content ?? delta?.reasoning;
      if (thinking) take('thinking', thinking);
      if (delta?.content) take('text', delta.content);
      // Only the model's context limits an answer, so running out of length means the chat is full.
      if (finish_reason) answer.end = finish_reason === 'length' ? 'full' : 'done';
      if (usage) answer.tokens = usage.completion_tokens;
    }
  } catch (err) {
    if (stop.aborted) answer.end = 'stopped';
    else console.error('the model stopped answering:', err);
  }
  if (answer.tokens && last > first) answer.tps = (answer.tokens - 1) / ((last - first) / 1000);
}
