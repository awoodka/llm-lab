import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { mkdtempSync } from 'node:fs';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';
import { setTimeout as wait } from 'node:timers/promises';
import { createApiApp, createPagesApp } from '../src/app.ts';
import { createChatApp } from '../src/chat/app.ts';
import { openChats, type Answer, type Chat } from '../src/chat/store.ts';
import { openDb } from '../src/db.ts';
import { ingest } from '../src/routes/api.ts';
import { MODEL, TOKEN, assertNoLeaks, bundle, codingBundle, probe } from './fixtures.ts';

/** A question as the model's server gets it, and the ways to answer it. */
type Asked = { body: any; say: (delta: object) => void; finish: (reason?: string) => void; drop: () => void; fail: () => void; refuse: (status: number, message: string) => void; hungUp: Promise<unknown> };

const asked: Asked[] = [];
/** Stands in for the model's server and for the public site. */
const upstream = createServer(async (req, res) => {
  const json = (body: unknown, status = 200) => res.writeHead(status, { 'content-type': 'application/json' }).end(JSON.stringify(body));
  if (req.url === '/v1/models') return json({ data: [{ id: 'served-id' }, { id: 'an-adapter' }] });
  if (req.url === '/hosting.json') return json({ ready: true, text: 'Model A' });
  const send = (event: unknown) => res.write(`data: ${typeof event === 'string' ? event : JSON.stringify(event)}\n\n`);
  let body = '';
  for await (const chunk of req) body += chunk;
  asked.push({
    body: JSON.parse(body),
    say: (delta) => send({ choices: [{ delta, finish_reason: null }] }),
    finish: (reason = 'stop') => {
      send({ choices: [{ delta: {}, finish_reason: reason }] });
      send({ choices: [], usage: { completion_tokens: 21 } });
      send('[DONE]');
      res.end();
    },
    drop: () => res.destroy(),
    fail: () => send({ error: { message: 'out of memory' } }),
    refuse: (status, message) => json({ error: { message } }, status),
    hungUp: once(res, 'close'),
  });
  upstream.emit('asked');
});
upstream.listen(0, '127.0.0.1');
await once(upstream, 'listening');
after(() => {
  upstream.closeAllConnections();
  upstream.close();
});
const url = `http://127.0.0.1:${(upstream.address() as AddressInfo).port}`;

type Sent = { event: string; data: any };
type Shown = Chat & { live: boolean };

async function all<T>(items: AsyncIterable<T>): Promise<T[]> {
  const list: T[] = [];
  for await (const item of items) list.push(item);
  return list;
}

/** A chat server on a database, used the way the page does. */
function chatOn(path = ':memory:') {
  const app = createChatApp(openChats(path), { modelUrl: `${url}/v1`, siteUrl: url });
  const call = (method: string, at: string, body?: unknown) =>
    app.request(at, { method, headers: { 'sec-fetch-site': 'same-origin', 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) });
  const read = async (id: string): Promise<Shown> => (await call('GET', `/chats/${id}`)).json();
  /** Sends what makes the model answer. */
  async function ask(at: string, body?: unknown): Promise<[Shown, Asked]> {
    const next = once(upstream, 'asked'), res = await call('POST', at, body);
    assert.equal(res.status, 200);
    await next;
    return [await res.json(), asked.at(-1)!];
  }
  /** Follows an answer the way EventSource does. */
  async function* watch(id: string): AsyncGenerator<Sent> {
    const res = await call('GET', `/chats/${id}/live`);
    assert.match(res.headers.get('content-type')!, /^text\/event-stream/);
    let rest = '';
    for await (const chunk of res.body!.pipeThrough(new TextDecoderStream())) {
      const events = (rest + chunk).split('\n\n');
      rest = events.pop()!;
      for (const [, event, data] of events.map((e) => e.match(/^event: (.+)\ndata: (.+)$/)!)) yield { event, data: JSON.parse(data) };
    }
  }
  /** Watches until the answer so far has this text, then leaves. */
  async function until(id: string, text: string) {
    let m = '';
    for await (const { event, data } of watch(id)) if ((m = event === 'text' ? m + data : data.text ?? m) === text) return;
    assert.fail(`the answer ended before "${text}"`);
  }
  const ended = async (id: string): Promise<Answer> => (await all(watch(id))).at(-1)!.data;
  return { app, call, read, ask, watch, until, ended };
}

/** What a watcher has once it puts together all that it was sent before the end. */
function pieced(events: Sent[]) {
  let m: Record<string, string> = {};
  for (const { event, data } of events) {
    if (event === 'answer') m = { thinking: data.thinking, text: data.text };
    else if (event !== 'end') m[event] += data;
  }
  return m;
}

const texts = (chat: Chat) => chat.messages.map((m) => m.text);
const tempDb = () => join(mkdtempSync(join(tmpdir(), 'chat-')), 'chat.db');

for (const name of ['reasoning_content', 'reasoning']) {
  test(`a question gets a streamed answer, and both are there later (thinking as ${name})`, async () => {
    const chat = chatOn();
    const [{ id, title, live }, model] = await chat.ask('/chats', { text: 'What is\na KV cache?' });
    assert.equal(title, 'What is a KV cache?');
    assert.ok(live);
    assert.deepEqual(model.body, { model: 'served-id', messages: [{ role: 'user', content: 'What is\na KV cache?' }], stream: true, stream_options: { include_usage: true } });

    const watching = all(chat.watch(id));
    model.say({ role: 'assistant', content: null });
    model.say({ [name]: 'Let me ' });
    model.say({ [name]: 'think.' });
    await wait(120);
    model.say({ content: 'Its ' });
    model.say({ content: 'memory, “é”.' });
    model.finish();
    const events = await watching;
    assert.deepEqual(pieced(events), { thinking: 'Let me think.', text: 'Its memory, “é”.' });

    const later = await chat.read(id), answer = later.messages[1] as Answer;
    assert.equal(later.live, false);
    assert.equal(later.messages.length, 2);
    assert.deepEqual([answer.text, answer.thinking, answer.model, answer.tokens, answer.end], ['Its memory, “é”.', 'Let me think.', 'Model A', 21, 'done']);
    assert.ok(answer.seconds! >= 0.1 && answer.seconds! < 2, `${answer.seconds} s of thinking`);
    assert.ok(answer.tps! > 10 && answer.tps! < 200, `20 tokens after the first in a bit over 0.12 s is not ${answer.tps} a second`);
    assert.deepEqual(events.at(-1), { event: 'end', data: answer }, 'the last event is the answer as saved');
    assert.deepEqual(await all(chat.watch(id)), [events.at(-1)], 'a late watcher gets the finished answer');

    const [, next] = await chat.ask(`/chats/${id}`, { text: 'And then?' });
    assert.deepEqual(next.body.messages.slice(1), [{ role: 'assistant', content: 'Its memory, “é”.' }, { role: 'user', content: 'And then?' }], 'old thinking is not sent again');
    next.finish();
    await chat.ended(id);
  });
}

test('an answer is finished and saved after its watcher left', async () => {
  const chat = chatOn();
  const [{ id }, model] = await chat.ask('/chats', { text: 'Hello' });
  model.say({ content: 'One ' });
  await chat.until(id, 'One ');
  model.say({ content: 'two' });
  model.finish();
  assert.equal((await chat.ended(id)).text, 'One two');
  assert.deepEqual(texts(await chat.read(id)), ['Hello', 'One two']);
});

test('a watcher who joins midway gets everything so far, then the rest', async () => {
  const chat = chatOn();
  const [{ id }, model] = await chat.ask('/chats', { text: 'Count' });
  const numbers = Array.from({ length: 300 }, (_, i) => `${i} `), watching = [all(chat.watch(id))];
  for (const [i, n] of numbers.entries()) {
    model.say(i < 100 ? { reasoning: n } : { content: n });
    if (i % 60 === 30) {
      await wait(5);
      watching.push(all(chat.watch(id)));
    }
  }
  model.finish();
  for (const events of await Promise.all(watching)) {
    assert.equal(events[0].event, 'answer');
    assert.deepEqual(pieced(events), { thinking: numbers.slice(0, 100).join(''), text: numbers.slice(100).join('') });
  }
});

test('stop keeps the text so far and hangs up on the model', async () => {
  const chat = chatOn();
  const [{ id }, model] = await chat.ask('/chats', { text: 'Go on forever' });
  model.say({ content: 'On and on' });
  await chat.until(id, 'On and on');
  const ended = chat.ended(id);
  assert.equal((await chat.call('DELETE', `/chats/${id}/live`)).status, 200);
  await model.hungUp;
  const answer = await ended;
  assert.deepEqual([answer.text, answer.end, answer.tokens], ['On and on', 'stopped', null]);
  assert.deepEqual((await chat.read(id)).messages[1], answer);
});

test('a dropped connection, a refusal or an error loses the answer, and asking again replaces it', async () => {
  const chat = chatOn();
  let [{ id }, model] = await chat.ask('/chats', { text: 'Hello' });
  model.say({ content: 'Half an ans' });
  await chat.until(id, 'Half an ans');
  model.drop();
  const half = await chat.ended(id);
  assert.deepEqual([half.end, half.text], ['lost', 'Half an ans']);

  [, model] = await chat.ask(`/chats/${id}/again`);
  assert.deepEqual(model.body.messages, [{ role: 'user', content: 'Hello' }]);
  model.refuse(500, 'out of memory');
  assert.equal((await chat.ended(id)).end, 'lost');

  [, model] = await chat.ask(`/chats/${id}/again`);
  model.fail();
  assert.equal((await chat.ended(id)).end, 'lost');

  [, model] = await chat.ask(`/chats/${id}`, { text: 'Still there?' });
  assert.deepEqual(model.body.messages, [{ role: 'user', content: 'Hello' }, { role: 'user', content: 'Still there?' }], 'an empty answer is left out');
  model.say({ content: 'Yes' });
  model.finish();
  await chat.ended(id);
  assert.deepEqual(texts(await chat.read(id)), ['Hello', '', 'Still there?', 'Yes']);
});

test('a chat that no longer fits the model says so', async () => {
  const chat = chatOn();
  const [{ id }, model] = await chat.ask('/chats', { text: 'A very long book' });
  model.refuse(400, "This model's maximum context length is 65536 tokens.");
  assert.equal((await chat.ended(id)).end, 'full');

  const [again, writing] = await chat.ask('/chats', { text: 'Another long book' });
  writing.say({ content: 'Once upon a' });
  writing.finish('length');
  const cut = await chat.ended(again.id);
  assert.deepEqual([cut.text, cut.end], ['Once upon a', 'full'], 'also when the room runs out in the middle of an answer');
});

test('one answer at a time in a chat', async () => {
  const chat = chatOn();
  const [{ id }, model] = await chat.ask('/chats', { text: 'First' });
  assert.equal((await chat.call('POST', `/chats/${id}`, { text: 'Second' })).status, 409);
  assert.equal((await chat.call('POST', `/chats/${id}/again`)).status, 409);
  model.say({ content: 'Done' });
  model.finish();
  await chat.ended(id);
  assert.deepEqual(texts(await chat.read(id)), ['First', 'Done']);
});

test('deleting a chat stops its answer and leaves nothing behind', async () => {
  const path = tempDb(), chat = chatOn(path);
  const [{ id }, model] = await chat.ask('/chats', { text: 'A secret' });
  const ended = chat.ended(id);
  assert.equal((await chat.call('DELETE', `/chats/${id}`)).status, 200);
  await model.hungUp;
  await ended;
  assert.equal((await chat.call('GET', `/chats/${id}`)).status, 404);
  assert.deepEqual(await (await chat.call('GET', '/chats')).json(), []);
  assert.equal(openChats(path).prepare('SELECT count(*) AS n FROM messages').get()!.n, 0);
});

test('a restart in the middle of an answer leaves the question, and asking again answers it', async () => {
  const path = tempDb();
  const [{ id }, unfinished] = await chatOn(path).ask('/chats', { text: 'Hello' });
  unfinished.say({ content: 'Hal' });

  const chat = chatOn(path), left = await chat.read(id);
  assert.equal(left.live, false);
  assert.deepEqual(texts(left), ['Hello', '']);
  assert.equal((await chat.ended(id)).end, 'lost');
  const [, model] = await chat.ask(`/chats/${id}/again`);
  model.say({ content: 'Hi' });
  model.finish();
  assert.equal((await chat.ended(id)).end, 'done');
  assert.deepEqual(texts(await chat.read(id)), ['Hello', 'Hi']);
});

test('the list has the newest chat first, titled with its opening words', async () => {
  const chat = chatOn();
  for (const text of ['  Short one ', 'word '.repeat(30), 'x'.repeat(200)]) {
    const [{ id }, model] = await chat.ask('/chats', { text });
    model.finish();
    await chat.ended(id);
    await wait(2);
  }
  const list: Chat[] = await (await chat.call('GET', '/chats')).json();
  assert.deepEqual(list.map((c) => c.title), [`${'x'.repeat(60)}…`, `${'word '.repeat(12).trim()}…`, 'Short one']);
  assert.ok(list.every((c) => Math.abs(Date.parse(c.updated_at) - Date.now()) < 60_000));
});

test('only the page itself can change anything', async () => {
  const chat = chatOn();
  const [{ id }, model] = await chat.ask('/chats', { text: 'Mine' });
  model.finish();
  await chat.ended(id);
  for (const site of ['cross-site', 'same-site', 'none', undefined]) {
    for (const [method, path] of [['POST', '/chats'], ['POST', `/chats/${id}`], ['POST', `/chats/${id}/again`], ['DELETE', `/chats/${id}`], ['DELETE', `/chats/${id}/live`]]) {
      const res = await chat.app.request(path, { method, headers: { 'content-type': 'application/json', ...(site && { 'sec-fetch-site': site }) }, body: method === 'POST' ? '{"text":"hi"}' : undefined });
      assert.equal(res.status, 403, `${method} ${path} from ${site}`);
    }
  }
  assert.deepEqual(texts(await chat.read(id)), ['Mine', '']);
  for (const text of ['', '  ', 7]) assert.equal((await chat.call('POST', '/chats', { text })).status, 400);
  assert.equal((await chat.call('POST', '/chats', { text: 'x'.repeat(2 * 1024 * 1024) })).status, 413);

  for (const path of ['/', `/c/${id}`, '/hosting', '/chats', `/chats/${id}`, `/chats/${id}/live`, '/chats/no-such-chat']) {
    const { headers } = await chat.call('GET', path);
    assert.equal(headers.get('cache-control'), 'no-store', path);
    assert.equal(headers.get('content-security-policy'), "default-src 'self'; frame-ancestors 'none'; base-uri 'none'", path);
    assert.deepEqual([headers.get('referrer-policy'), headers.get('x-content-type-options')], ['no-referrer', 'nosniff'], path);
  }
});

test('the page is called Woodchat for every chat and model, says nothing private, and loads only what the server has', async () => {
  process.env.PUBLIC_ORIGIN = 'https://site.example.test';
  const { app } = chatOn(), html = await (await app.request('/')).text();
  delete process.env.PUBLIC_ORIGIN;
  assert.match(html, /href="https:\/\/site\.example\.test\/benchmarks"/);
  assert.match(html, /<title>Woodchat<\/title>/);
  assert.match(html, /<h1>Woodchat<\/h1>/);
  assertNoLeaks(html, '/');
  assert.doesNotMatch(html, /<script>|<style| style=| on\w+=/, 'the security policy would refuse it');
  const sources = [...html.matchAll(/(?:<script src|<link rel="(?:preload|stylesheet|icon)" href)="([^"]+)"/g)].map((m) => m[1]);
  assert.equal(sources.length, 7);
  for (const source of sources) {
    const res = await app.request(source), [path, query] = source.split('?');
    assert.equal(res.status, 200, source);
    const version = createHash('sha256').update(Buffer.from(await res.arrayBuffer())).digest('hex').slice(0, 8);
    if (/\.(css|js)$/.test(path)) assert.equal(query, `v=${version}`, source);
  }
});

test('a browser that still holds the page Open WebUI had here gets to the chat', async () => {
  const { app } = chatOn(), page = await (await app.request('/')).text();
  assert.equal(await (await app.request('/new')).text(), page, "the site's link, an address Open WebUI never had");
  assert.deepEqual(await (await app.request('/_app/version.json')).json(), { version: 'woodchat' }, 'the old page learns that it is old');
  assert.equal((await app.request('/error')).headers.get('location'), '/new', 'and loads this address');
});

test('the chat stays open when the site cannot be reached', async () => {
  const says = async (siteUrl: string) => (await createChatApp(openChats(':memory:'), { modelUrl: `${url}/v1`, siteUrl }).request('/hosting')).json();
  assert.deepEqual(await says(url), { ready: true, text: 'Model A' });
  assert.deepEqual(await says('http://127.0.0.1:9'), { ready: true, text: 'Local model' });
});

test('the site says what the chat is running, or why it is off', async () => {
  process.env.INGEST_TOKEN = TOKEN;
  const db = openDb(':memory:'), api = createApiApp(db);
  for (const b of [bundle(), codingBundle('a', (t) => t <= 30), codingBundle('b', (t, round) => t <= 20 + round)]) ingest(db, b, false);
  const put = (path: string, body: unknown) => api.request(`/api${path}`, { method: 'PUT', headers: { authorization: `Bearer ${TOKEN}`, 'content-type': 'application/json' }, body: JSON.stringify(body) });
  const says = async (state: Parameters<typeof probe>[0]) => (await createPagesApp(db, probe(state)).request('/hosting.json')).json();
  const on = (text: string) => ({ ready: true, text }), off = (text: string) => ({ ready: false, text });

  assert.deepEqual(await says('up'), on('Local model'), 'nobody said what is hosted');
  await put('/hosted', { ref: 'model-a/fast' });
  assert.deepEqual(await says('up'), on('Model A'));
  assert.deepEqual(await says('starting'), off('Model A is loading. This takes a few minutes.'));
  assert.deepEqual(await says('offline'), off('Chat is off. The model is not running.'));
  await put('/hosted/pause', { paused: true, reason: 'bench', ref: 'model-b/fast' });
  assert.deepEqual(await says('offline'), off('Chat is paused. The GPU is benchmarking Model B.'));
  await put('/hosted/pause', { paused: true, reason: 'lab', ref: null, note: 'training a model' });
  assert.deepEqual(await says('offline'), off('Chat is off. training a model'));

  await put('/hosted', { ref: 'model-b/other-config' });
  assert.deepEqual(await says('up'), on('Model B'), 'a config without results of its own');
  await put('/hosted', { ref: `${MODEL}/default` });
  assert.deepEqual(await says('up'), on('Gemma 3 4B IT W4A16'), 'no coding result yet');
  await put('/hosted', { ref: 'brand-new-model/32k' });
  assert.deepEqual(await says('up'), on('brand-new-model'), 'nothing published yet');
});
