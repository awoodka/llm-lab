// The chat page. The server owns the chats and writes the answers. This shows them and passes on what the person does.
// Sending a question and coming back to one are the same: read the chat, then watch its answer.
(() => {
  const $ = (selector) => document.querySelector(selector);
  const esc = (s) => s.replace(/[&<>"]/g, (ch) => `&#${ch.charCodeAt(0)};`);
  const box = $('textarea'), scroll = $('#scroll'), talk = $('#talk'), trouble = $('#trouble');

  let hosting = null; // what the site says is running
  let chats = [];
  let open = null; // the chat on screen, or null on a new one
  let source = null; // the stream of an answer in progress
  let listed = ''; // the list's HTML
  /** The id in the address, or undefined on a new chat. */
  const here = () => location.pathname.split('/')[2];

  // What the model writes is untrusted: its HTML shows as text and its pictures become links.
  const md = markdownit({ html: false, linkify: true }).disable('image');
  md.linkify.set({ fuzzyLink: false }); // or main.py and README.md would link to websites
  const code = (text, lang) =>
    `<div class="code"><p><span>${esc(lang || 'text')}</span><button type="button" data-do="copy">Copy</button></p><pre><code>${esc(text.trimEnd())}</code></pre></div>`;
  Object.assign(md.renderer.rules, {
    fence: (tokens, i) => code(tokens[i].content, tokens[i].info.trim().split(/\s/)[0]),
    code_block: (tokens, i) => code(tokens[i].content),
    table_open: () => '<div class="wide"><table>',
    table_close: () => '</table></div>',
    link_open: (tokens, i, options, env, self) => {
      tokens[i].attrSet('target', '_blank');
      tokens[i].attrSet('rel', 'noopener noreferrer');
      return self.renderToken(tokens, i, options);
    },
  });
  // The page's security policy ignores style attributes, so the alignment of a column becomes a class.
  md.core.ruler.push('align', ({ tokens }) => {
    for (const t of tokens) if (t.attrGet('style')) t.attrs = [['class', t.attrGet('style').replace('text-align:', '')]];
  });

  /** The server's reply, or null. A chat that is gone (404) or is being answered (409) isn't trouble: it changed on another screen. */
  async function api(path, method = 'GET', body) {
    const res = await fetch(path, { method, headers: body && { 'content-type': 'application/json' }, body: body && JSON.stringify(body) }).catch(() => null);
    trouble.hidden = !!res && (res.ok || res.status === 404 || res.status === 409);
    return res?.ok ? res.json() : null;
  }

  async function readHosting() {
    const now = await api('/hosting');
    if (!now || JSON.stringify(now) === JSON.stringify(hosting)) return;
    hosting = now;
    $('#hello h1').textContent = now.title;
    $('#hello p').innerHTML = esc(now.line) + (now.solved ? ` Solved <a href="${$('.foot').href}">${esc(now.solved)}</a>.` : '');
    $('#line').textContent = now.line ? `${now.title}. ${now.line}` : now.title;
    follow(() => talk.querySelectorAll('article').forEach(foot));
    size();
  }

  function when(iso) {
    const date = new Date(iso), now = new Date();
    const days = Math.round((new Date(now).setHours(0, 0, 0, 0) - new Date(date).setHours(0, 0, 0, 0)) / 864e5);
    if (days < 8) return ['Today', 'Yesterday'][Math.max(days, 0)] ?? 'Last week';
    return date.toLocaleDateString('en-US', { month: 'long', year: date.getFullYear() === now.getFullYear() ? undefined : 'numeric' });
  }
  function list() {
    const row = (c) => `<li><a href="/c/${c.id}">${esc(c.title)}</a><button type="button" data-do="drop" aria-label="Delete ${esc(c.title)}">Delete</button></li>`;
    const html = [...Map.groupBy(chats, (c) => when(c.updated_at))].map(([name, group]) => `<h2>${name}</h2><ul>${group.map(row).join('')}</ul>`).join('');
    if (html !== listed) $('#list').innerHTML = listed = html;
    for (const a of document.querySelectorAll('#list a')) a.ariaCurrent = a.pathname === location.pathname ? 'page' : null;
  }
  async function readChats() {
    chats = (await api('/chats')) ?? chats;
    list();
  }

  // The children of #talk are the open chat's messages, one for one.
  const messageOf = (node) => open.messages[[...talk.children].indexOf(node)];
  const isLive = (m) => open.live && m === open.messages.at(-1);
  function turn(m) {
    const node = document.createElement(m.role === 'user' ? 'div' : 'article');
    if (m.role === 'user') Object.assign(node, { className: 'you', textContent: m.text });
    else node.innerHTML = '<details><summary></summary><p></p></details><div class="text"></div><footer></footer>';
    return node;
  }
  function draw(node) {
    const m = messageOf(node), [details, text] = node.children, [summary, thinking] = details.children;
    details.hidden = !m.thinking && !(isLive(m) && !m.text);
    summary.textContent = m.seconds === null ? 'Thinking' : `Thought for ${m.seconds} s`;
    thinking.textContent = m.thinking;
    // Only the blocks that changed are replaced, so the others can be selected and copied while the rest arrives.
    const page = document.createElement('template');
    page.innerHTML = md.render(m.text);
    const blocks = [...page.content.children];
    blocks.forEach((block, i) => {
      if (!text.children[i]) text.append(block);
      else if (!text.children[i].isEqualNode(block)) text.children[i].replaceWith(block);
    });
    while (text.children.length > blocks.length) text.lastChild.remove();
    foot(node);
  }
  const ending = (m) => ({ stopped: 'Stopped.', lost: 'The model stopped answering.', full: `This chat is too long for ${m.model}. Start a new chat.` })[m.end];
  function foot(node) {
    const m = messageOf(node);
    if (isLive(m)) return;
    const model = hosting && m.model !== hosting.title && m.model, tokens = m.tokens && `${m.tokens} tokens${m.tps ? ` at ${Math.round(m.tps)} tok/s` : ''}`;
    node.lastChild.innerHTML = `
      ${ending(m) ? `<span class="bad">${esc(ending(m))}</span>` : ''}
      ${m.text ? '<button type="button" data-do="copy">Copy</button>' : ''}
      <button type="button" data-do="again"${hosting?.ready ? '' : ' disabled'}>Try again</button>
      ${ending(m) ? '' : `<span>${esc([model, tokens].filter(Boolean).join(' · '))}</span>`}`;
  }

  const gap = () => scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight;
  const far = () => { $('.latest').hidden = !open || gap() < 160; };
  /** Changes the conversation and stays at its end, if that is where the reader was. */
  function follow(change, end = gap() < 60) {
    change();
    if (end) scroll.scrollTop = scroll.scrollHeight;
    far();
  }
  function show(chat, end) {
    source?.close();
    source = null;
    open = chat;
    document.title = `${chat?.title ?? 'Chat'} · Local Inference`;
    $('#bar b').textContent = chat?.title ?? '';
    document.body.classList.toggle('talking', !!chat);
    follow(() => {
      talk.replaceChildren(...(chat?.messages ?? []).map(turn));
      talk.querySelectorAll('article').forEach(draw);
    }, end);
    if (chat?.live) watch(chat.messages, talk.lastChild);
    list();
    size();
  }
  function watch(messages, node) {
    const stream = source = new EventSource(`/chats/${open.id}/live`);
    let frame = 0;
    const redraw = () => {
      frame = 0;
      if (source === stream) follow(() => draw(node));
    };
    const on = (event, change) => stream.addEventListener(event, (e) => {
      change(JSON.parse(e.data));
      frame ||= requestAnimationFrame(redraw);
    });
    on('answer', (whole) => { messages[messages.length - 1] = whole; });
    on('thinking', (piece) => { messages.at(-1).thinking += piece; });
    on('text', (piece) => { messages.at(-1).text += piece; });
    stream.addEventListener('end', (e) => {
      messages[messages.length - 1] = JSON.parse(e.data);
      open.live = false;
      redraw();
      source = null;
      stream.close();
      size();
      $('#say').textContent = ending(messages.at(-1)) ?? 'Answer finished.';
    });
    // The browser reconnects by itself unless the server refused. Then the timer below tries again.
    stream.onerror = () => { if (stream.readyState === EventSource.CLOSED && source === stream) source = null; };
    $('#say').textContent = 'Answering.';
  }

  /** Shows the chat that the address names, unless it is on screen as it is now. */
  async function readChat() {
    const id = here();
    if (!id) return open && show(null, true);
    const chat = await api(`/chats/${id}`);
    if (here() !== id) return;
    if (!chat) return trouble.hidden && home();
    const same = open?.id === id;
    if (same && chat.messages.length === open.messages.length && (chat.live ? source : JSON.stringify(chat.messages) === JSON.stringify(open.messages))) return;
    show(chat, same ? undefined : true);
  }
  function home() {
    history.replaceState(null, '', '/');
    show(null, true);
  }
  const refresh = () => { readHosting(); readChats(); readChat(); };

  /** Has the server answer in this chat, or in a new one, and shows it. */
  async function answer(path, body) {
    const id = here(), chat = await api(path, 'POST', body);
    if (!chat) return trouble.hidden && refresh();
    if (here() === id) {
      if (!id) history.pushState(null, '', `/c/${chat.id}`);
      show(chat, true);
    }
    readChats();
    return chat;
  }
  async function send(text) {
    box.value = '';
    size();
    if (await answer(here() ? `/chats/${here()}` : '/chats', { text })) return;
    box.value = text;
    size();
  }
  const acts = {
    again: () => answer(`/chats/${here()}/again`),
    async copy(button) {
      await navigator.clipboard.writeText(button.closest('.code')?.querySelector('code').textContent ?? messageOf(button.closest('article')).text.trim());
      button.textContent = 'Copied';
      setTimeout(() => { button.textContent = 'Copy'; }, 1600);
    },
    async drop(button) {
      const a = button.previousSibling;
      if (!confirm(`Delete “${a.textContent}”?`)) return;
      await api(a.pathname.replace('/c/', '/chats/'), 'DELETE');
      if (trouble.hidden && a.pathname === location.pathname) home();
      readChats();
    },
  };

  /** Fits the box to its text, and the button to what it can do. */
  function size() {
    box.style.height = 'auto';
    box.style.height = `${Math.min(box.scrollHeight, 200)}px`;
    sessionStorage.draft = box.value; // so that it outlives a reload
    const live = !!open?.live, button = $('.send');
    document.body.classList.toggle('answering', live);
    button.ariaLabel = live ? 'Stop' : 'Send';
    button.disabled = !live && !(hosting?.ready && box.value.trim());
  }

  $('#ask').addEventListener('submit', (e) => {
    e.preventDefault();
    if (open?.live) api(`/chats/${open.id}/live`, 'DELETE');
    else if (hosting?.ready && box.value.trim()) send(box.value.trim());
  });
  box.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' || e.shiftKey || e.isComposing || !matchMedia('(hover: hover)').matches) return;
    e.preventDefault();
    if (!open?.live) $('#ask').requestSubmit();
  });
  box.addEventListener('input', size);
  scroll.addEventListener('scroll', far);
  document.addEventListener('click', (e) => {
    const hit = (selector) => e.target.closest(selector), { classList } = document.body, link = hit('#list a, .fresh');
    if (hit('.fold')) classList.toggle(matchMedia('(max-width: 800px)').matches ? 'side' : 'folded');
    if (link) classList.remove('side');
    if (hit('.latest')) scroll.scrollTo({ top: scroll.scrollHeight, behavior: open.live || matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    if (hit('[data-do]')) acts[hit('[data-do]').dataset.do](hit('[data-do]'));
    if (!link || e.ctrlKey || e.metaKey || e.shiftKey) return;
    e.preventDefault();
    if (link.pathname !== location.pathname) history.pushState(null, '', link.href);
    readChat();
    if (link.matches('.fresh')) box.focus();
  });
  addEventListener('popstate', readChat);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
  setInterval(() => {
    if (document.hidden) return;
    readHosting();
    if (open?.live && !source) readChat();
  }, 20_000);

  document.body.classList.toggle('talking', location.pathname !== '/');
  box.value = sessionStorage.draft ?? '';
  size();
  refresh();
  // A font that arrives late moves the end.
  document.fonts.ready.then(() => follow(() => {}, true));
})();
