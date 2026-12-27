/** The front page's map: tasks solved against speed, laid out as shares of the plot from its bottom left corner. */
import type { Board, Standing } from './board.ts';

export type Tick = { value: number; at: number };
export type Dot = {
  s: Standing;
  x: number;
  y: number;
  /** No other model both solves more and runs faster. */
  best: boolean;
  /** Where the name goes, so that names keep clear of each other. */
  side: Side;
};
export type ModelMap = { dots: Dot[]; solved: Tick[]; speed: Tick[] };

const SIDES = ['right', 'left', 'below-right', 'below-left', 'above-right', 'above-left'] as const;
export type Side = (typeof SIDES)[number];

/** The narrowest phone plot, where a name stands alone, and the narrowest wide one, where its setup is under it. In pixels. */
const SCREENS = [{ w: 300, h: 390, line: 7, name: 18 }, { w: 500, h: 450, line: 8, name: 36 }];
/** How far a name stands from the middle of its dot, as in style.css. */
const ASIDE = 12, OFF = 6;

export function modelMap(b: Board): ModelMap {
  const { standings, tasks } = b;
  const step = niceStep(tasks / 8), lowest = Math.min(...standings.map((s) => s.solved));
  const bottom = Math.max(0, (Math.floor(lowest / step) - 1) * step);
  const fastest = Math.max(...standings.map((s) => s.tps)), stride = niceStep(fastest / 3);
  const end = Math.ceil((fastest * 1.15) / (stride / 2)) * (stride / 2);

  const up = (solved: number) => (solved - bottom) / (tasks - bottom), across = (tps: number) => tps / end;
  const ticks = (from: number, to: number, by: number, at: (n: number) => number) =>
    Array.from({ length: Math.ceil((to - from) / by) }, (_, i) => from + i * by).map((value) => ({ value, at: at(value) }));

  const dots = standings.map((s) => ({
    s, x: across(s.tps), y: up(s.solved),
    best: !standings.some((o) => o.solved >= s.solved && o.tps >= s.tps && (o.solved > s.solved || o.tps > s.tps)),
  }));
  return {
    dots: placeNames(dots),
    solved: [...ticks(bottom, tasks - step / 2, step, up), { value: tasks, at: 1 }],
    speed: ticks(0, end + 1, stride, across).filter((t) => t.at <= 1),
  };
}

/** 1, 2 or 5 times a power of ten, whichever is nearest. */
function niceStep(rough: number): number {
  const power = 10 ** Math.floor(Math.log10(rough));
  return Math.max(1, [1, 2, 5, 10].map((n) => n * power).reduce((a, b) => (Math.abs(b - rough) < Math.abs(a - rough) ? b : a)));
}

type Box = { x: number; y: number; w: number; h: number };
const shared = (a: Box, b: Box) =>
  Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));

/** Gives each name the side that covers least of the other names, the dots, the dashed line and the plot's edge. */
function placeNames(dots: Omit<Dot, 'side'>[]): Dot[] {
  const placed: Dot[] = dots.map((d) => ({ ...d, side: 'right' }));
  const line = frontier(dots).flatMap((d, i, all) => {
    const next = all[i + 1];
    return next ? Array.from({ length: 20 }, (_, k) => ({ x: d.x + ((next.x - d.x) * (k + 0.5)) / 20, y: d.y + ((next.y - d.y) * (k + 0.5)) / 20 })) : [];
  });
  const screens = SCREENS.map((screen) => {
    const mark = (r: number) => (p: { x: number; y: number }): Box => ({ x: p.x * screen.w - r, y: p.y * screen.h - r, w: 2 * r, h: 2 * r });
    const name = ({ s, x, y }: Dot, side: Side): Box => {
      const w = Math.max(80, s.name.length * screen.line), h = screen.name;
      const up = side.startsWith('above') ? OFF : side.startsWith('below') ? -OFF - h : -h / 2;
      return { x: x * screen.w + (side.endsWith('right') ? ASIDE : -ASIDE - w), y: y * screen.h + up, w, h };
    };
    return { name, marks: [...dots.map(mark(7)), ...line.map(mark(3))], plot: { x: 0, y: 0, w: screen.w, h: screen.h + 24 } };
  });
  // Each pass lets every name move away from where the others are now.
  for (let pass = 0; pass < 8; pass++) {
    for (const d of placed) {
      const cost = (side: Side) => sum(screens.map(({ name, marks, plot }) => {
        const box = name(d, side), over = (boxes: Box[]) => sum(boxes.map((b) => shared(box, b)));
        return over(marks) + 4 * over(placed.filter((o) => o !== d).map((o) => name(o, o.side))) + 4 * (box.w * box.h - shared(box, plot));
      }));
      d.side = SIDES.reduce((best, side) => (cost(side) < cost(best) ? side : best));
    }
  }
  return placed;
}

const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

/** The models worth picking, slowest first: each next one is faster and solves less. */
export const frontier = <T extends { x: number; best: boolean }>(dots: T[]) => dots.filter((d) => d.best).sort((a, b) => a.x - b.x);
