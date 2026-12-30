/*
  Value scales for shares and signed differences, with honest axis labelling.

  shareScale(kind, max, width)    "linear" | "sqrt" | "log" scale from 0 to max over [0, width].
                                  The log scale cannot show zero, so zero gets its own lane at
                                  the left edge, labelled "0" and separated by a break mark.
  signedScale(lo, hi, width)      linear scale that always contains zero (differences)
  scaleWords(kind)                the words added to an axis title: "square-root scale", "log scale"

  Every returned scale has: x(v) -> px, ticks (values), zeroLane (px, 0 unless log), kind.
*/
import { scaleLinear, scaleLog, scaleSqrt } from "d3-scale";
import { linearTicks } from "./Axis";
import { niceCeil } from "./theme";

export type ScaleKind = "linear" | "sqrt" | "log";

export type ValueScale = {
  kind: ScaleKind;
  x: (v: number) => number;
  ticks: number[];
  zeroLane: number;
  domain: [number, number];
};

const SQRT_STEPS = [0, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1];

function spaced(ticks: number[], x: (v: number) => number, minGap: number): number[] {
  const out: number[] = [];
  let last = -Infinity;
  ticks.forEach((t, i) => {
    const px = x(t);
    const isLast = i === ticks.length - 1;
    if (px - last >= minGap) {
      out.push(t);
      last = px;
    } else if (isLast && out.length > 1) {
      out[out.length - 1] = t;
      last = px;
    }
  });
  return out;
}

export function shareScale(kind: ScaleKind, maxIn: number, width: number, minPositive = 0): ValueScale {
  const max = niceCeil(Math.max(maxIn, 1e-4));
  const gap = width < 420 ? 44 : 52;
  if (kind === "sqrt") {
    const s = scaleSqrt().domain([0, max]).range([0, width]).clamp(true);
    const candidates = SQRT_STEPS.filter((t) => t <= max * 1.0001);
    if (candidates[candidates.length - 1] < max) candidates.push(max);
    return { kind, x: (v) => s(Math.max(0, v)), ticks: spaced(candidates, (v) => s(v), gap), zeroLane: 0, domain: [0, max] };
  }
  if (kind === "log") {
    // Room between the zero lane and the first decade so "0" and its neighbour never touch.
    const lane = 36;
    const lo = 10 ** Math.floor(Math.log10(Math.max(minPositive || max / 1000, max / 1e5)));
    const s = scaleLog().domain([lo, max]).range([lane, width]).clamp(true);
    const raw: number[] = [];
    for (let p = Math.log10(lo); p <= Math.log10(max) + 1e-9; p += 1) {
      [1, 2, 5].forEach((m) => {
        const v = m * 10 ** p;
        if (v >= lo * 0.999 && v <= max * 1.0001) raw.push(Number(v.toPrecision(6)));
      });
    }
    const ticks = [0, ...spaced(raw, (v) => s(v), gap)];
    return { kind, x: (v) => (v <= 0 ? 0 : s(Math.max(lo, v))), ticks, zeroLane: lane, domain: [lo, max] };
  }
  const s = scaleLinear().domain([0, max]).range([0, width]);
  return { kind: "linear", x: (v) => s(v), ticks: spaced(linearTicks(0, max, width < 420 ? 3 : 5), (v) => s(v), gap), zeroLane: 0, domain: [0, max] };
}

export function signedScale(loIn: number, hiIn: number, width: number): ValueScale {
  const lo = Math.min(0, loIn);
  const hi = Math.max(0, hiIn);
  const span = hi - lo || 1;
  const pad = span * 0.06;
  const s = scaleLinear()
    .domain([lo < 0 ? lo - pad : 0, hi > 0 ? hi + pad : 0])
    .range([0, width])
    .nice(width < 420 ? 3 : 5);
  const [d0, d1] = s.domain() as [number, number];
  const ticks = spaced(linearTicks(d0, d1, width < 420 ? 3 : 5), (v) => s(v), width < 420 ? 44 : 52);
  return { kind: "linear", x: (v) => s(v), ticks, zeroLane: 0, domain: [d0, d1] };
}

export function scaleWords(kind: ScaleKind): string {
  return kind === "sqrt" ? " (square-root scale)" : kind === "log" ? " (log scale)" : "";
}
