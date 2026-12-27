import { serve } from '@hono/node-server';
import { createChatApp } from './app.ts';
import { openChats } from './store.ts';

const modelUrl = process.env.MODEL_URL?.replace(/\/+$/, '');
if (!modelUrl) throw new Error('MODEL_URL is missing: the model server, ending in /v1');
const siteUrl = (process.env.SITE_URL ?? 'http://127.0.0.1:3000').replace(/\/+$/, '');
const hostname = process.env.HOST ?? '127.0.0.1';

serve({ fetch: createChatApp(openChats(), { modelUrl, siteUrl }).fetch, hostname, port: Number(process.env.PORT ?? 3200) }, (info) => console.log(`chat listening on http://${hostname}:${info.port}`));
