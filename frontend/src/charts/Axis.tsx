/*
  Axes with units. Tick labels are figures (mono, condensed, --ink-3); titles are plain words
  with the unit ("Free cash, USD millions"). The y title sits above the axis, horizontal, so it
  is never rotated or clipped. Gridlines are --line and optional.

  <AxisX scale={x} ticks={[1, 5, 10]} y={h} title="Business day" format={numTick} />
  <AxisY scale={y} ticks={[0, 5, 10]} width={w} title="Free cash, USD millions" grid />

  AxisX props: scale (number -> px), ticks, y (baseline, usually the plot height), format,
               title, titleAlign "start" | "end" (default "start"), grid + gridTo (draws
               vertical gridlines from 0 to gridTo)
  AxisY props: scale, ticks, width (plot width, for gridlines), format, title, grid,
               side "left" | "right"

  yTickWidth(ticks, format) estimates the left margin a set of tick labels needs.
*/
import { textWidth } from "./interaction";
import { numTick } from "./theme";

type Scale = (v: number) => number;

type AxisXProps = {
  scale: Scale;
  ticks: number[];
  y: number;
  format?: (v: number) => string;
  title?: string;
  titleAlign?: "start" | "end";
  /** Horizontal offset of a start-aligned title, for example to start it at the svg edge. */
  titleX?: number;
  grid?: boolean;
  gridTo?: number;
  width?: number;
};

export function AxisX({ scale, ticks, y, format = numTick, title, titleAlign = "start", titleX = 0, grid = false, gridTo = 0, width }: AxisXProps) {
  return (
    <g className="mbc-axis" aria-hidden="true">
      {grid &&
        ticks.map((t) => <line key={`g${t}`} className="mbc-grid" x1={scale(t)} x2={scale(t)} y1={gridTo} y2={y} />)}
      <line className="mbc-baseline" x1={0} x2={width ?? scale(ticks[ticks.length - 1] ?? 0)} y1={y} y2={y} />
      {ticks.map((t) => {
        // A tick at either edge of the plot is anchored inward so it is never cut by the frame.
        const px = scale(t);
        const right = width ?? scale(ticks[ticks.length - 1] ?? 0);
        const half = textWidth(format(t), 10.5, true) / 2;
        const anchor = px - half < -2 ? "start" : px + half > right + 2 && px > right - 4 ? "end" : "middle";
        return (
          <text key={t} className="mbc-tick mb-figure" x={anchor === "start" ? Math.max(px - 3, 0) : px} y={y + 18} textAnchor={anchor}>
            {format(t)}
          </text>
        );
      })}
      {title && (
        <text className="mbc-axis-title" x={titleAlign === "end" ? (width ?? 0) : titleX} y={y + 40} textAnchor={titleAlign}>
          {title}
        </text>
      )}
    </g>
  );
}

type AxisYProps = {
  scale: Scale;
  ticks: number[];
  width: number;
  format?: (v: number) => string;
  title?: string;
  grid?: boolean;
  side?: "left" | "right";
  /** Margin left of the plot, so the title can start at the figure's edge. */
  offset?: number;
  /** Baseline of the title above the plot (default -14); raise it to clear a row of labels. */
  titleY?: number;
};

export function AxisY({ scale, ticks, width, format = numTick, title, grid = true, side = "left", offset = 0, titleY = -14 }: AxisYProps) {
  const right = side === "right";
  return (
    <g className="mbc-axis" aria-hidden="true">
      {grid && ticks.map((t) => <line key={`g${t}`} className="mbc-grid" x1={0} x2={width} y1={scale(t)} y2={scale(t)} />)}
      {ticks.map((t) => (
        <text
          key={t}
          className="mbc-tick mb-figure"
          x={right ? width + 8 : -8}
          y={scale(t)}
          dy="0.34em"
          textAnchor={right ? "start" : "end"}
        >
          {format(t)}
        </text>
      ))}
      {title && (
        <text className="mbc-axis-title" x={right ? width + offset : -offset} y={titleY} textAnchor={right ? "end" : "start"}>
          {title}
        </text>
      )}
    </g>
  );
}

/** Margin needed left of the plot for a set of y tick labels. */
export function yTickWidth(ticks: number[], format: (v: number) => string = numTick, size = 11): number {
  return Math.ceil(Math.max(0, ...ticks.map((t) => textWidth(format(t), size, true)))) + 14;
}

/** Evenly spaced ticks from 0 (or lo) to max in `count` steps. */
export function linearTicks(lo: number, hi: number, count = 4): number[] {
  if (hi === lo) return [lo];
  const raw = (hi - lo) / count;
  const p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  const start = Math.ceil(lo / step - 1e-9) * step;
  for (let v = start; v <= hi + step * 1e-6; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

/** Business-day ticks for a 30-day horizon that fit the width. */
export function dayTicks(horizon: number, width: number, first = 1): number[] {
  const step = width < 360 ? 10 : width < 620 ? 5 : 5;
  const out = [first];
  for (let d = step; d <= horizon; d += step) if (d > first) out.push(d);
  return out;
}
