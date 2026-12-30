/*
  Day-indexed series helpers (Series from data/stress.ts: values[d] at the close of day d).

  seriesPoint(series, d)          the value of day d as a Figure, so it can carry source
                                  attributes and be formatted like any figure; its source
                                  field names the day ("<series field>, day d")
  seriesPath(values, x, y, step)  SVG path through the non-null values; a null breaks the line
  bandPath(lo, hi, x, y, step)    closed band between two value arrays
  seriesExtent(list)              [min, max] over every non-null value (and interval ends)
*/
import type { Figure } from "../data/core";
import type { Series } from "../data/stress";

export function seriesPoint(series: Series, d: number): Figure {
  const value = series.values[d] ?? null;
  const lower = series.lower?.[d];
  const upper = series.upper?.[d];
  return {
    value,
    unit: series.unit,
    status: value === null ? "not_applicable" : series.status,
    source: { file: series.source.file, field: `${series.source.field}, day ${d}` },
    ...(lower !== null && lower !== undefined ? { lower } : {}),
    ...(upper !== null && upper !== undefined ? { upper } : {}),
    ...(series.trials !== undefined ? { trials: series.trials } : {}),
  };
}

type Pos = (v: number) => number;

export function seriesPath(values: (number | null)[], x: Pos, y: Pos, step = false, from = 0): string {
  let d = "";
  let open = false;
  values.forEach((v, i) => {
    const day = i + from;
    if (v === null || v === undefined || !Number.isFinite(v)) {
      open = false;
      return;
    }
    const px = x(day);
    const py = y(v);
    if (!open) {
      d += `M${px},${py}`;
      open = true;
    } else d += step ? `H${px}V${py}` : `L${px},${py}`;
  });
  return d;
}

export function bandPath(lo: (number | null)[], hi: (number | null)[], x: Pos, y: Pos, step = false): string {
  const pts: [number, number, number][] = [];
  lo.forEach((l, i) => {
    const h = hi[i];
    if (l !== null && l !== undefined && h !== null && h !== undefined) pts.push([i, l, h]);
  });
  if (pts.length < 2) return "";
  let top = "";
  pts.forEach(([i, , h], k) => {
    top += k === 0 ? `M${x(i)},${y(h)}` : step ? `H${x(i)}V${y(h)}` : `L${x(i)},${y(h)}`;
  });
  let bottom = "";
  for (let k = pts.length - 1; k >= 0; k -= 1) {
    const [i, l] = pts[k];
    bottom += step && k < pts.length - 1 ? `V${y(l)}H${x(i)}` : `L${x(i)},${y(l)}`;
  }
  return `${top}${bottom}Z`;
}

export function seriesExtent(list: (Series | undefined)[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  list.forEach((s) => {
    if (!s) return;
    [s.values, s.lower ?? [], s.upper ?? []].forEach((arr) =>
      arr.forEach((v) => {
        if (v === null || v === undefined || !Number.isFinite(v)) return;
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }),
    );
  });
  return Number.isFinite(lo) ? [lo, hi] : [0, 1];
}
