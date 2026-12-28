import { randomUUID } from 'node:crypto';
import { Hono, type Context } from 'hono';
import { bodyLimit } from 'hono/body-limit';
import { HTTPException } from 'hono/http-exception';
import { stream } from 'hono/streaming';
import { z } from 'zod';
import type { Db } from '../db.ts';
import { UNNAMED, type Hosting } from '../hosting.ts';
import { staticRoutes } from '../static.ts';
import { ask, type Watcher } from './model.ts';
import { ChatPage } from './page.tsx';
import { addChat, addTurn, deleteChat, getChat, getChats, saveAnswer, type Answer, type Chat } from './store.ts';

/** An answer being written. The server owns it, so it gets finished and saved whether or not anybody watches. */
type Running = { answer: Answer; stop: AbortController; watchers: Set<Watcher> };

const HEADERS = {
  'content-security-policy': "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
  'referrer-policy': 'no-referrer',
  'x-content-type-options': 'nosniff',
  'cache-control': 'no-store',
};
/** The site not answering is no reason to block the chat. */
const UNKNOWN: Hosting = { ready: true, text: UNNAMED };
const Body = z.object({ text: z.string().trim().min(1) });

/** A question's opening words, on one line. */
function titleOf(text: string) {
  const line = text.replace(/\s+/g, ' ');
  const [title] = line.match(/^(?:.{1,60}(?= |$)|.{60})/u)!;
  return title === line ? line : `${title}…`;
}

/** The private chat: its page and its chats. It asks the model at `modelUrl` and the public site at `siteUrl`. */
export function createChatApp(db: Db, { modelUrl, siteUrl }: { modelUrl: string; siteUrl: string }) {
  const app = new Hono();
  const running = new Map<string, Running>();

  const hosting = (): Promise<Hosting> =>
    fetch(`${siteUrl}/hosting.json`, { signal: AbortSignal.timeout(5000) }).then((res) => (res.ok ? res.json() : UNKNOWN)).catch(() => UNKNOWN);

  /** Starts answering a question, or the last one again. The answer is saved as `lost` until it ends, so that is how a restart leaves it. */
  function start(id: string, question: string | null): Chat {
    const answer: Answer = { role: 'assistant', text: '', thinking: '', model: '', seconds: null, tokens: null, tps: null, end: 'lost' };
    const row = addTurn(db, id, question, answer);
    const chat = getChat(db, id)!;
    const stop = new AbortController(), watchers = new Set<Watcher>();
    const tell: Watcher = (event, data) => watchers.forEach((watcher) => watcher(event, data));
    running.set(id, { answer, stop, watchers });
    void (async () => {
      answer.model = (await hosting()).text;
      await ask(modelUrl, chat.messages.slice(0, -1), answer, stop.signal, tell);
      saveAnswer(db, row, answer);
      running.delete(id);
      tell('end', answer);
    })();
    return chat;
  }

  const show = (c: Context, chat: Chat) => c.json({ ...chat, live: running.has(chat.id) });
  /** The chat that the address names. */
  function chatOf(c: Context): Chat {
    const chat = getChat(db, c.req.param('id')!);
    if (!chat) throw new HTTPException(404);
    return chat;
  }
  function idle(chat: Chat): string {
    if (running.has(chat.id)) throw new HTTPException(409);
    return chat.id;
  }
  async function textOf(c: Context) {
    const body = Body.safeParse(await c.req.json().catch(() => null));
    if (!body.success) throw new HTTPException(400);
    return body.data.text;
  }

  app.use(async (c, next) => {
    for (const [name, value] of Object.entries(HEADERS)) c.header(name, value);
    // Cloudflare Access signs in with a cookie, which a browser would also send for another site's page.
    if (!['GET', 'HEAD'].includes(c.req.method) && c.req.header('sec-fetch-site') !== 'same-origin') return c.text('Forbidden', 403);
    await next();
  });
  app.use(bodyLimit({ maxSize: 2 * 1024 * 1024 }));
  staticRoutes(app);

  for (const path of ['/', '/new', '/c/:id']) app.get(path, (c) => c.html(ChatPage()));
  // Open WebUI was here before, and a browser can open its saved page for days without asking. That page goes to /error
  // without its server, and loads it afresh if there is a new version. The site links to /new, which has no saved page.
  app.get('/_app/version.json', (c) => c.json({ version: 'woodchat' }));
  app.get('/error', (c) => c.redirect('/new'));
  app.get('/hosting', async (c) => c.json(await hosting()));
  app.get('/chats', (c) => c.json(getChats(db)));
  app.get('/chats/:id', (c) => show(c, chatOf(c)));

  app.post('/chats', async (c) => {
    const text = await textOf(c), id = randomUUID();
    addChat(db, id, titleOf(text));
    return show(c, start(id, text));
  });
  app.post('/chats/:id', async (c) => {
    const text = await textOf(c);
    return show(c, start(idle(chatOf(c)), text));
  });
  app.post('/chats/:id/again', (c) => show(c, start(idle(chatOf(c)), null)));
  app.delete('/chats/:id', (c) => {
    const { id } = chatOf(c);
    running.get(id)?.stop.abort();
    deleteChat(db, id);
    return c.json({ ok: true });
  });

  app.get('/chats/:id/live', (c) => {
    const { id, messages } = chatOf(c), run = running.get(id);
    c.header('content-type', 'text/event-stream');
    return stream(c, async (out) => {
      const left = Promise.withResolvers<void>();
      const send: Watcher = (event, data) => {
        void out.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
        if (event === 'end') left.resolve();
      };
      // Cloudflare closes a stream that is quiet for too long.
      const beat = setInterval(() => out.write(': still here\n\n'), 15_000);
      out.onAbort(left.resolve);
      run?.watchers.add(send);
      if (run) send('answer', run.answer);
      else send('end', messages.at(-1));
      await left.promise;
      clearInterval(beat);
      run?.watchers.delete(send);
    });
  });
  app.delete('/chats/:id/live', (c) => {
    running.get(chatOf(c).id)?.stop.abort();
    return c.json({ ok: true });
  });

  return app;
}
