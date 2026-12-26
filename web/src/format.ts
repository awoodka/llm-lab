import { CODING_TIER } from './contract.ts';

export const DASH = '—';

export function num(v: number | null | undefined, digits?: number): string {
  if (v == null || Number.isNaN(v)) return DASH;
  const d = digits ?? (Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2);
  return v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
}

export function gb(bytes: number | null | undefined): string {
  return bytes == null ? DASH : `${num(bytes / 1e9, 2)} GB`;
}

export function depthLabel(d: number): string {
  if (d === 0) return '0';
  return d % 1024 === 0 ? `${d / 1024}k` : d >= 1000 ? `${num(d / 1000, 1)}k` : String(d);
}

export function date(iso: string | null | undefined): string {
  return iso ? iso.slice(0, 16).replace('T', ' ') : DASH;
}

const ENGINES: Record<string, string> = { vllm: 'vLLM' };

export function engineLabel(engine: string): string {
  return ENGINES[engine] ?? engine;
}

const METHODS: Record<string, string> = {
  'http-sampled': 'default sampling',
  'http-greedy': 'greedy',
  http: 'chat benchmark',
};

export function methodLabel(method: string): string {
  return METHODS[method] ?? method;
}

/** How a run was measured, for history tables and run pages. */
export function runKind(r: { kind: string; tier: string | null }): string {
  if (r.kind === 'speed') return 'chat benchmark';
  return r.tier === CODING_TIER ? 'Terminal-Bench' : `${r.kind} (${r.tier})`;
}

export function modelUrl(slug: string, configSlug?: string): string {
  return `/m/${encodeURIComponent(slug)}${configSlug ? `?c=${encodeURIComponent(configSlug)}` : ''}`;
}
