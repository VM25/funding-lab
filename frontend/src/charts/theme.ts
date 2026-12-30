/*
  Chart constants: motion timing, the five policy styles and small shared helpers.

  Colour never tells the policies apart. Each policy has its own line pattern and marker shape
  and is labelled directly; the selected one is drawn in full ink, the others recede.
  Dash patterns and markers are the ones in tokens.css (--dash-*) and ui/policy.ts, so a
  chart and a label elsewhere on the page draw a policy the same way.
  Policy keys arrive from the data (selection logic only, never shown); the slugs used in the
  address bar are accepted too.
*/

/** One easing for every chart transition (tokens.css --ease-out). */
export const EASE = [0.23, 1, 0.32, 1] as const;
/** Selection and data changes: 200ms. */
export const DUR_STATE = 0.2;
/** One-time reveal of a chart the first time it scrolls into view. */
export const DUR_REVEAL = 0.75;

export type MarkerShape = "circle" | "square" | "diamond" | "triangle" | "ring";

export type PolicyStyle = {
  /** SVG stroke-dasharray; "none" for a solid line. */
  dash: string;
  shape: MarkerShape;
  /** Display order. */
  order: number;
};

const STYLES: Record<string, PolicyStyle> = {
  no_sales: { dash: "none", shape: "circle", order: 0 },
  waterfall: { dash: "8 4", shape: "square", order: 1 },
  buffer: { dash: "2 4", shape: "diamond", order: 2 },
  borrowed_buffer: { dash: "8 3 2 3", shape: "triangle", order: 3 },
  rolling_horizon: { dash: "14 5", shape: "ring", order: 4 },
};

const ALIAS: Record<string, string> = {
  "never-sells": "no_sales",
  never_sells: "no_sales",
  "borrowed-buffer": "borrowed_buffer",
  optimising: "rolling_horizon",
  "rolling-horizon": "rolling_horizon",
};

const FALLBACK: PolicyStyle = { dash: "none", shape: "circle", order: 9 };

export function policyKey(key: string | undefined): string {
  if (!key) return "";
  return ALIAS[key] ?? key;
}

/** Line pattern and marker of a policy; unknown keys get a solid line and a circle. */
export function policyStyle(key: string | undefined): PolicyStyle {
  return STYLES[policyKey(key)] ?? FALLBACK;
}

/** Sort helper: the policies in their fixed display order. */
export function byPolicyOrder<T>(get: (item: T) => string | undefined) {
  return (a: T, b: T) => policyStyle(get(a)).order - policyStyle(get(b)).order;
}

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Rounded "nice" ceiling for an axis maximum. */
export function niceCeil(v: number): number {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  const n = v / p;
  const step = n <= 1 ? 1 : n <= 1.2 ? 1.2 : n <= 1.5 ? 1.5 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 3 ? 3 : n <= 4 ? 4 : n <= 5 ? 5 : n <= 6 ? 6 : n <= 8 ? 8 : 10;
  return step * p;
}

/** Shares are fractions; tick labels show percentages without the unit (the axis title carries it). */
export function pctTick(fraction: number): string {
  const pct = fraction * 100;
  const abs = Math.abs(pct);
  // Below 1, two significant digits so neighbouring ticks never print alike (0.1 and 0.15).
  const digits = abs === 0 ? 0 : abs < 1 ? smallDigits(abs) : abs < 10 && !Number.isInteger(pct) ? 1 : 0;
  return trimZeros(pct.toFixed(digits), pct < 0);
}

/** Plain number tick (USD millions, days, severity). */
export function numTick(v: number): string {
  const abs = Math.abs(v);
  const digits = abs === 0 ? 0 : abs < 1 ? Math.max(2, smallDigits(abs)) : abs < 10 && !Number.isInteger(v) ? 1 : 0;
  return trimZeros(v.toFixed(digits), v < 0);
}

/** Decimals that keep two significant digits of a value below 1. */
function smallDigits(abs: number): number {
  return Math.min(6, -Math.floor(Math.log10(abs)) + 1);
}

function trimZeros(text: string, negative: boolean): string {
  let t = text.includes(".") ? text.replace(/0+$/, "").replace(/\.$/, "") : text;
  if (t === "-0") t = "0";
  return negative && t.startsWith("-") ? `−${t.slice(1)}` : t;
}
