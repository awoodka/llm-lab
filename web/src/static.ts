import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import type { Hono } from 'hono';

const FILES: Record<string, [string, string]> = {
  '/static/theme.css': ['../public/theme.css', 'text/css; charset=utf-8'],
  '/static/style.css': ['../public/style.css', 'text/css; charset=utf-8'],
  '/static/charts.js': ['../public/charts.js', 'text/javascript; charset=utf-8'],
  '/static/chat.css': ['../public/chat.css', 'text/css; charset=utf-8'],
  '/static/chat.js': ['../public/chat.js', 'text/javascript; charset=utf-8'],
  '/static/favicon.svg': ['../public/favicon.svg', 'image/svg+xml'],
  '/static/host-grotesk-latin.woff2': ['../public/host-grotesk-latin.woff2', 'font/woff2'],
  '/static/young-serif-latin.woff2': ['../public/young-serif-latin.woff2', 'font/woff2'],
  '/static/chart.umd.min.js': ['../node_modules/chart.js/dist/chart.umd.min.js', 'text/javascript; charset=utf-8'],
  '/static/markdown-it.umd.min.js': ['../node_modules/markdown-it/dist/browser/markdown-it.umd.min.js', 'text/javascript; charset=utf-8'],
};

const cache = new Map<string, Buffer>();

function read(route: string): Buffer {
  let body = process.env.NODE_ENV === 'production' ? cache.get(route) : undefined;
  if (!body) {
    body = readFileSync(new URL(FILES[route][0], import.meta.url));
    cache.set(route, body);
  }
  return body;
}

/**
 * The address of a stylesheet or script. Cloudflare has browsers keep both for 4 hours whatever our header says, so
 * new content needs a new address.
 */
export const asset = (route: string) => `${route}?v=${createHash('sha256').update(read(route)).digest('hex').slice(0, 8)}`;

export function staticRoutes(app: Hono) {
  for (const [route, [, type]] of Object.entries(FILES)) {
    app.get(route, (c) =>
      c.body(new Uint8Array(read(route)), 200, { 'content-type': type, 'cache-control': type === 'font/woff2' ? 'public, max-age=31536000, immutable' : 'no-cache' }));
  }
}
