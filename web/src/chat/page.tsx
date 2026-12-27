import type { Child } from 'hono/jsx';
import { raw } from 'hono/html';
import { siteConfig } from '../site.ts';
import { asset } from '../static.ts';

const Icon = (props: { class?: string; children: Child }) => (
  <svg class={props.class} viewBox="0 0 20 20" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    {props.children}
  </svg>
);
const SideIcon = () => <Icon><rect x="3" y="4" width="14" height="12" rx="2" /><path d="M8 4v12" /></Icon>;
const PlusIcon = () => <Icon><path d="M10 4v12M4 10h12" /></Icon>;

/** The frame of the chat page. It is the same for every chat and every model; public/chat.js fills it in. */
export const ChatPage = () => {
  const { publicOrigin } = siteConfig();
  return (
    <>
      {raw('<!doctype html>')}
      <html lang="en">
        <head>
          <meta charset="utf-8" />
          <meta name="viewport" content="width=device-width, initial-scale=1, interactive-widget=resizes-content" />
          <title>Chat · Local Inference</title>
          <link rel="icon" href="/static/favicon.svg" type="image/svg+xml" />
          <link rel="preload" href="/static/young-serif-latin.woff2" as="font" type="font/woff2" crossorigin="" />
          <link rel="preload" href="/static/host-grotesk-latin.woff2" as="font" type="font/woff2" crossorigin="" />
          <link rel="stylesheet" href={asset('/static/theme.css')} />
          <link rel="stylesheet" href={asset('/static/chat.css')} />
          <script src={asset('/static/markdown-it.umd.min.js')} defer></script>
          <script src={asset('/static/chat.js')} defer></script>
        </head>
        <body>
          <aside>
            <a class="logo" href={`${publicOrigin}/`}>Local Inference</a>
            <button type="button" class="icon fold" aria-label="Hide chats"><SideIcon /></button>
            <a class="fresh" href="/"><PlusIcon />New chat</a>
            <nav id="list" aria-label="Chats"></nav>
            <a class="foot" href={`${publicOrigin}/benchmarks`}>Benchmarks</a>
          </aside>
          <button type="button" id="shade" class="fold" aria-hidden="true" tabindex={-1}></button>
          <div id="bar">
            <button type="button" class="icon fold" aria-label="Show chats"><SideIcon /></button>
            <b></b>
            <a class="icon fresh" href="/" aria-label="New chat"><PlusIcon /></a>
          </div>
          <main>
            <div id="scroll"><div id="talk"></div></div>
            <div id="hello"><h1></h1><p class="muted"></p></div>
            <form id="ask">
              <button type="button" class="icon latest" aria-label="Go to the end" hidden><Icon><path d="M10 4v11.5M5 10.8l5 4.9 5-4.9" /></Icon></button>
              <div class="box">
                <textarea rows={1} placeholder="Ask anything" aria-label="Message"></textarea>
                <button class="send" aria-label="Send" disabled>
                  <Icon class="go"><path d="M10 16V4.5M5 9.2l5-4.9 5 4.9" /></Icon>
                  <Icon class="halt"><rect x="5.5" y="5.5" width="9" height="9" rx="1" fill="currentColor" /></Icon>
                </button>
              </div>
              <p id="trouble" role="alert" hidden>Could not reach the chat. Reload the page.</p>
              <p id="line" class="muted"></p>
            </form>
          </main>
          <p id="say" role="status"></p>
        </body>
      </html>
    </>
  );
};
